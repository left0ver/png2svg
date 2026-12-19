"""Apply every focused geometric proposal without a planner or model.

Use the same frozen intermediate CAD input, conflict rules and SVG checks.
The optional model run is compared by hash only after emitting all results.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from run_local_drawings import KIT, sha, verify_source

sys.path.insert(0, str(KIT))
from agent_assemblies import cross_marks, parking, round_seating
from agent_lift import assemblies, confirmed, frames
from agent_ownership import refine_lifts
from agent_workspace import safe_check
from cad_blocks import apply
from svg_compiler_v4 import emit_svg_v4, verify_svg_v4


def all_tools(
    image, prepared, dest, *, lifts=False, keep_marks=False, lift_roles=False
):
    verify_source(image, prepared)
    primary = prepared / "primary"
    gray = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2GRAY)
    mask = cv2.imread(str(primary / "text_mask.png"), 0) > 127
    texts = json.loads((primary / "ocr_texts.json").read_text())["texts"]
    before = json.loads((primary / "primitives.json").read_text())["primitives"]
    raw = json.loads((prepared / "raw.json").read_text())
    baseline = json.loads((primary / "pipeline_v4_summary.json").read_text())[
        "verification"
    ]
    if not baseline["strict_valid"]:
        raise ValueError("Invalid control input")
    groups = {
        "parking": parking(gray, raw, before, texts),
        "seating": round_seating(gray, before),
    }
    if not keep_marks:
        groups["cross_marks"] = cross_marks(gray, before)
    if lifts or lift_roles:
        groups["lifts"] = confirmed(before, assemblies(gray, before, frames(gray, raw)))
        if lift_roles:
            groups["lifts"] = refine_lifts(gray.shape, before, groups["lifts"])
    current = before
    seen = set()
    taken = []
    applied = {}
    rejected = {}
    final = baseline
    with TemporaryDirectory() as d:
        previous = prepared / "baseline.svg"
        for key, props in groups.items():
            ids = {i for p in props for i in [*p.remove, *p.labels]}
            if not props:
                continue
            if seen & ids:
                rejected[key] = "overlap"
                continue
            items = [q.copy() for q in current]
            stats = apply(items, props)
            if stats.get("conflicts") or sum(stats.values()) != len(props):
                rejected[key] = "conflict"
                continue
            svg = Path(d) / (key + ".svg")
            emit_svg_v4(gray.shape[1], gray.shape[0], items, texts, svg)
            check = verify_svg_v4(
                svg, gray, Path(d), prims=items, tmask=mask, render_images=False
            )
            if safe_check(check, baseline):
                current, previous, final = items, svg, check
                taken.append(key)
                seen.update(ids)
                applied[key] = {
                    "parts": stats,
                    "added": sum(len(p.add) for p in props),
                    "removed": sum(len(p.remove) for p in props),
                    "relabelled": sum(len(p.labels) for p in props),
                }
            else:
                rejected[key] = "verification"
        shutil.copyfile(previous, dest)
    return {
        "available": [k for k, v in groups.items() if v],
        "applied": taken,
        "changes": applied,
        "rejected": rejected,
        "ink_before": baseline["rendered_geo_4px"]["f1"],
        "ink_after": final["rendered_geo_4px"]["f1"],
        "preparation": sha(prepared / "manifest.json"),
        "source_sha256": sha(image),
        "baseline": sha(prepared / "baseline.svg"),
        "output": sha(dest),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--lift-roles",
        action="store_true",
        help="Reassign unclaimed lift lines by geometry (implies --lifts)",
    )
    parser.add_argument(
        "--lifts", action="store_true", help="Reconstruct corroborated lift components"
    )
    parser.add_argument(
        "--keep-marks", action="store_true", help="Preserve ambiguous crossed circles"
    )
    parser.add_argument(
        "--compare",
        type=Path,
        help="Optional directory from run_local_drawings.py --deepseek or --replay",
    )
    args = parser.parse_args()
    images = sorted(args.dataset.glob("*/input/drawing.png"))
    if not images or (args.out.exists() and any(args.out.iterdir())):
        parser.error("Provide a valid image directory and empty output")
    svgs = args.out / "svgs"
    svgs.mkdir(parents=True)
    rows = {}
    for img in images:
        tid = img.parent.parent.name
        rows[tid] = all_tools(
            img,
            args.prepared / tid,
            svgs / (tid + ".svg"),
            lifts=args.lifts,
            lift_roles=args.lift_roles,
            keep_marks=args.keep_marks,
        )
        print(tid, rows[tid]["applied"], flush=True)
    if args.compare:
        for tid, r in rows.items():
            d = json.loads((args.compare / "work" / tid / "trace.json").read_text())
            if (
                d["preparation"] != sha(args.prepared / tid / "manifest.json")
                or d["stages"]["A"]["sha256"] != r["baseline"]
                or d["source_sha256"] != r["source_sha256"]
            ):
                raise ValueError("Mismatched inputs for " + tid)
            r["model"] = sha(args.compare / "svgs" / (tid + ".svg"))
            if d["stages"]["C"]["sha256"] != r["model"]:
                raise ValueError("Mismatched model output for " + tid)
    report = {
        "lifts": args.lifts or args.lift_roles,
        "lift_roles": args.lift_roles,
        "keep_marks": args.keep_marks,
        "tasks": rows,
        "changed": [t for t, r in rows.items() if r["baseline"] != r["output"]],
        "model_differences": [t for t, r in rows.items() if r["output"] != r["model"]]
        if args.compare
        else None,
    }
    (args.out / "results.json").write_text(json.dumps(report, indent=2))
    print(
        "changed",
        report["changed"],
        "different from model",
        report["model_differences"],
    )


if __name__ == "__main__":
    main()
