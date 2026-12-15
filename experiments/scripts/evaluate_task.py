#!/usr/bin/env python3
"""Evaluate a predicted SVG with official selftest.py (--native) and build visual diff."""

import argparse
import collections
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "AI4E-2026-public-png2svg"
SCORER_PY = ROOT / ".venv-scorer" / "bin" / "python"
CHROME_BIN = "/usr/bin/google-chrome-stable"


def render_overlay(input_png: Path, pred_svg: Path, out_dir: Path) -> dict:
    """Render pred SVG and generate a color-coded diff image against input PNG."""
    code = f"""
import io
import cairosvg
import numpy as np
from PIL import Image

inp = Image.open({str(input_png)!r}).convert("L")
w, h = inp.size
png_bytes = cairosvg.svg2png(url={str(pred_svg)!r}, output_width=w, output_height=h, background_color="white")
pred = Image.open(io.BytesIO(png_bytes)).convert("L")
pred.save({str(out_dir / "rendered_pred.png")!r})

inp_ink = np.array(inp) < 220
pred_ink = np.array(pred) < 220

# White canvas; overlap=black, missed(input only)=red, extra(pred only)=blue
rgb = np.full((h, w, 3), 255, dtype=np.uint8)
only_inp = inp_ink & (~pred_ink)
only_pred = pred_ink & (~inp_ink)
both = inp_ink & pred_ink
rgb[only_inp] = [230, 50, 50]     # red = missed from input
rgb[only_pred] = [30, 110, 240]   # blue = hallucinated / misaligned pred
rgb[both] = [20, 20, 20]          # black = exact pixel overlap

# Save full and downscaled (max 1800px) overlay for crisp inspection
ov = Image.fromarray(rgb)
scale = min(1.0, 1800.0 / max(w, h))
if scale < 1.0:
    ov_small = ov.resize((int(w * scale), int(h * scale)), Image.Resampling.AREA if hasattr(Image.Resampling, "AREA") else Image.Resampling.BILINEAR)
else:
    ov_small = ov
ov_small.save({str(out_dir / "overlay.png")!r})
print(f"pixels_inp={{int(inp_ink.sum())}} pixels_pred={{int(pred_ink.sum())}} exact_overlap={{int(both.sum())}}")
"""
    res = subprocess.run([str(SCORER_PY), "-c", code], capture_output=True, text=True)
    return {"ok": res.returncode == 0, "stdout": res.stdout.strip(), "stderr": res.stderr[-400:].strip()}


def inspect_svg_stats(svg_path: Path) -> dict:
    try:
        tree = ET.parse(svg_path)
        root = tree.getroot()
    except Exception as e:
        return {"parse_error": str(e)}
    tags = collections.Counter(el.tag.split("}")[-1] for el in root.iter() if el is not root)
    sems = collections.Counter(
        el.attrib.get("data-semantic-name", "<none>")
        for el in root.iter()
        if el is not root and el.tag.split("}")[-1] in ("line", "path", "circle")
    )
    return {
        "width": root.attrib.get("width"),
        "height": root.attrib.get("height"),
        "viewBox": root.attrib.get("viewBox"),
        "tags": dict(tags),
        "semantics": dict(sems),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score predicted SVG with official selftest and summarize.")
    ap.add_argument("task_id", help="Three-digit task ID, e.g. 001")
    ap.add_argument("svg_path", type=Path, help="Path to predicted SVG")
    ap.add_argument("--run-name", help="Result folder name (default: <task_id>)")
    args = ap.parse_args()

    run_name = args.run_name or args.task_id
    out_dir = ROOT / "experiments" / "results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cats = json.loads((DATASET / args.task_id / "selftest" / "reference" / "categories.json").read_text(encoding="utf-8"))
    cat_map = {str(c["id"]): c["name"] for c in cats}

    env = os.environ.copy()
    env["SVG_TEXT_BROWSER"] = CHROME_BIN
    cmd = [str(SCORER_PY), str(DATASET / "selftest" / "selftest.py"), args.task_id, str(args.svg_path.resolve()), "--native"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)

    m = re.search(r"reward=([0-9.eE+-]+)\s+(/\S+)", proc.stdout)
    if proc.returncode != 0 or not m:
        err_report = {
            "task_id": args.task_id,
            "scorer_returncode": proc.returncode,
            "stdout": proc.stdout[-1500:],
            "stderr": proc.stderr[-1500:],
        }
        (out_dir / "eval_summary.json").write_text(json.dumps(err_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"SCORER FAILED for {args.task_id}: rc={proc.returncode}\n{proc.stderr[-600:]}")
        return

    run_dir = Path(m.group(2))
    reward_data = json.loads((run_dir / "reward.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    svg_stats = inspect_svg_stats(args.svg_path)
    ov_info = render_overlay(DATASET / args.task_id / "input" / "drawing.png", args.svg_path, out_dir)

    # Build readable semantic breakdown
    sem_rows = []
    for cid, st in sorted(metrics.get("semantic", {}).get("per_class", {}).items(), key=lambda kv: int(kv[0])):
        sem_rows.append(
            {
                "id": int(cid),
                "name": cat_map.get(cid, cid),
                "tp": round(st.get("tp", 0.0), 2),
                "fp": round(st.get("fp", 0.0), 2),
                "fn": round(st.get("fn", 0.0), 2),
                "precision": round(st.get("precision", 0.0), 4),
                "recall": round(st.get("recall", 0.0), 4),
                "f1": round(st.get("f1", 0.0), 4),
            }
        )

    prim = metrics.get("primitives", {})
    txt = metrics.get("text", {})
    rend = metrics.get("rendered_geometry", {})

    summary = {
        "task_id": args.task_id,
        "run_name": run_name,
        "scorer_run_dir": str(run_dir),
        "reward": reward_data,
        "strict_violations": metrics.get("strict_violations", []),
        "errors": metrics.get("errors", []),
        "format_warnings_count": len(metrics.get("format_warnings", [])),
        "format_warnings_sample": metrics.get("format_warnings", [])[:10],
        "excluded_geometry_count": len(metrics.get("excluded_geometry", [])),
        "ignored_invisible_count": metrics.get("ignored_invisible_count", 0),
        "svg_stats": svg_stats,
        "primitives": {
            "f1": prim.get("f1"),
            "precision": prim.get("precision"),
            "recall": prim.get("recall"),
            "tp": prim.get("tp"),
            "fp": prim.get("fp"),
            "fn": prim.get("fn"),
            "per_type": prim.get("per_type"),
        },
        "semantic_macro_f1": metrics.get("semantic", {}).get("macro_f1"),
        "semantic_per_class": sem_rows,
        "rendered_geometry": rend,
        "text": {
            "f1": txt.get("f1"),
            "precision": txt.get("precision"),
            "recall": txt.get("recall"),
            "tp": txt.get("tp"),
            "fp": txt.get("fp"),
            "fn": txt.get("fn"),
            "unmatched_pred_sample": txt.get("unmatched_prediction", [])[:12],
            "unmatched_ref_sample": txt.get("unmatched_reference", [])[:12],
        },
        "overlay": ov_info,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact Markdown summary
    md = [
        f"# Evaluation Summary — Task {args.task_id} ({run_name})",
        "",
        "## Headline Scores (0–100 scale)",
        f"- **Total Reward**: **{reward_data.get('reward', 0)*100:.2f}** (strict_valid={reward_data.get('strict_valid')})",
        f"- **Primitive F1 (40%)**: {reward_data.get('primitive_f1', 0)*100:.2f} (P={prim.get('precision',0)*100:.1f}%, R={prim.get('recall',0)*100:.1f}%, TP={prim.get('tp')}, FP={prim.get('fp')}, FN={prim.get('fn')})",
        f"- **Semantic Macro F1 (30%)**: {reward_data.get('semantic_macro_f1', 0)*100:.2f}",
        f"- **Rendered Geometry F1 (20%)**: {reward_data.get('geometry_rendered_f1', 0)*100:.2f} (P={rend.get('precision',0)*100:.1f}%, R={rend.get('recall',0)*100:.1f}%, pred_px={rend.get('pred_pixels')}, gt_px={rend.get('gt_pixels')})",
        f"- **Text F1 (10%)**: {reward_data.get('text_f1', 0)*100:.2f} (P={txt.get('precision',0)*100:.1f}%, R={txt.get('recall',0)*100:.1f}%, TP={txt.get('tp')}, FP={txt.get('fp')}, FN={txt.get('fn')})",
        "",
        "## Format & SVG Stats",
        f"- strict_violations={summary['strict_violations']} | errors={summary['errors']}",
        f"- format_warnings={summary['format_warnings_count']} | excluded_geometry={summary['excluded_geometry_count']} | ignored_invisible={summary['ignored_invisible_count']}",
        f"- SVG tags: `{svg_stats.get('tags')}`",
        f"- SVG semantics: `{svg_stats.get('semantics')}`",
        "",
        "## Primitive Breakdown by Type",
    ]
    for ptype, pst in (prim.get("per_type") or {}).items():
        md.append(
            f"- **{ptype}**: F1={pst.get('f1',0)*100:.2f}% (P={pst.get('precision',0)*100:.1f}%, R={pst.get('recall',0)*100:.1f}%, TP={pst.get('tp')}, FP={pst.get('fp')}, FN={pst.get('fn')})"
        )
    md.extend(["", "## Semantic Breakdown by Class", "| Class | TP | FP | FN | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for r in sem_rows:
        flag = " (FP-ONLY!)" if (r["tp"] == 0 and r["fn"] == 0 and r["fp"] > 0) else ""
        md.append(
            f"| `{r['name']}`{flag} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']*100:.1f}% | {r['recall']*100:.1f}% | {r['f1']*100:.1f}% |"
        )
    if summary["format_warnings_sample"]:
        md.extend(["", "## Sample Format Warnings"] + [f"- `{w}`" for w in summary["format_warnings_sample"][:5]])
    if summary["text"]["unmatched_ref_sample"]:
        md.extend(["", "## Sample Unmatched Ref Chars (first 8)"] + [f"- `{x}`" for x in summary["text"]["unmatched_ref_sample"][:8]])
    if summary["text"]["unmatched_pred_sample"]:
        md.extend(["", "## Sample Unmatched Pred Chars (first 8)"] + [f"- `{x}`" for x in summary["text"]["unmatched_pred_sample"][:8]])
    md.extend(["", f"## Overlay Info", f"- `{ov_info}`", f"- Overlay image: `{out_dir / 'overlay.png'}`"])

    (out_dir / "eval_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"EVAL {args.task_id}: total={reward_data.get('reward',0)*100:.2f} | prim={reward_data.get('primitive_f1',0)*100:.1f} | sem={reward_data.get('semantic_macro_f1',0)*100:.1f} | rend={reward_data.get('geometry_rendered_f1',0)*100:.1f} | text={reward_data.get('text_f1',0)*100:.1f}")


if __name__ == "__main__":
    main()
