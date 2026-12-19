#!/usr/bin/env python3
"""Independent Verifier & 10-Task Benchmark Harness for PNG2SVG v4.

Supports:
  --mode audit    : Run dataset integrity (SHA256) + anti-leakage static code audit only
  --mode v3       : Reproduce v3 baseline (and optionally populate _cache_v3 for fast ablations)
  --mode ocr      : Ablation of ocr_v4.py + v3 vectorizer/semantics (with v4 per-char SVG emit)
  --mode vec      : Ablation of vectorize_v4.py + v3 OCR/semantics (or --use-v4-ocr)
  --mode sem      : Ablation of semantic_v4.py + v3 OCR/vectorizer (or --use-v4-ocr/--use-v4-vec)
  --mode offline  : End-to-end pipeline_v4.py --no-vlm (subprocess)
  --mode full     : End-to-end pipeline_v4.py --vlm (subprocess) + latency/cost telemetry

All scoring uses the official unmodified native scorer:
  SVG_TEXT_BROWSER=/usr/bin/google-chrome-stable .venv-scorer/bin/python \
    AI4E-2026-public-png2svg/selftest/selftest.py <tid> <svg_path> --native
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import html
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import tokenize
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "AI4E-2026-public-png2svg"
EXPERIMENTS = ROOT / "experiments"
KIT_DIR = EXPERIMENTS / "png2svg_kit"
TRAIN_DIR = EXPERIMENTS / "train"
RESULTS_ROOT = EXPERIMENTS / "results"
SCORER_PY = ROOT / ".venv-scorer" / "bin" / "python"
TOOLS_PY = ROOT / ".venv-tools" / "bin" / "python"
CHROME_BIN = "/usr/bin/google-chrome-stable"
BASELINE_V3_JSON = EXPERIMENTS / "v3_10task_sweep.json"
DATASET_SHA_BASELINE = RESULTS_ROOT / "dataset_sha256_baseline.txt"
CACHE_V3_DIR = RESULTS_ROOT / "_cache_v3"

ALL_TASKS = [f"{i:03d}" for i in range(1, 11)]
V3_PI_DEEPSEEK_REF = {"001": 74.08, "004": 55.49, "008": 74.13}

VALID_SEMANTICS = {
    "annotation", "grid",
    "single_leaf_door", "double_leaf_door", "unequal_leaf_double_door", "other_door",
    "elevator", "stairs",
    "sink", "urinal", "toilet", "bathtub", "squat_toilet", "other_plumbing_fixture", "drain",
    "table", "chair", "bed", "sofa",
    "opening", "glass", "wall",
    "concrete_column", "steel_column", "concrete_beam", "steel_beam",
    "parking_space", "foundation", "pile", "rebar", "fire_hydrant",
}

# Exact unique dimensions of public tasks 001..010 (excluding generic 4120)
PUBLIC_UNIQUE_DIMS = {1998, 2428, 2977, 2621, 2208, 4047, 4049, 3655, 1728, 2192}
PUBLIC_TIDS = set(ALL_TASKS)
FORBIDDEN_DATASET_TOKENS = (
    "AI4E-2026-public-png2svg",
    "reference.svg",
    "reference_black.svg",
    "gt.json",
    "semantic_alternatives.json",
    "svg_scorer_core",
    "selftest.py",
)


def build_tools_env() -> dict[str, str]:
    env = os.environ.copy()
    nv_base = ROOT / ".venv-tools" / "lib" / "python3.12" / "site-packages" / "nvidia"
    lib_dirs = sorted(str(p) for p in nv_base.glob("*/lib") if p.is_dir())
    if lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    return env


def load_v3_baseline() -> dict[str, dict[str, Any]]:
    data = json.loads(BASELINE_V3_JSON.read_text(encoding="utf-8"))
    return {row["tid"]: row for row in data}


# ---------------------------------------------------------------------------
# 1. STRICT DATASET INTEGRITY & ANTI-LEAKAGE AUDIT
# ---------------------------------------------------------------------------

def check_dataset_integrity() -> dict[str, Any]:
    if not DATASET_SHA_BASELINE.is_file():
        return {"ok": False, "error": f"Baseline SHA file missing: {DATASET_SHA_BASELINE}"}

    expected: dict[str, str] = {}
    for line in DATASET_SHA_BASELINE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        sha, path = line.split(None, 1)
        expected[str(ROOT / path.strip())] = sha.strip()

    actual: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(DATASET):
        dirnames[:] = [d for d in dirnames if d not in ("results", "__pycache__")]
        for fn in filenames:
            fp = Path(dirpath) / fn
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            actual[str(fp)] = h

    modified = sorted(p for p in expected if p in actual and expected[p] != actual[p])
    missing = sorted(p for p in expected if p not in actual)
    added = sorted(p for p in actual if p not in expected)
    ok = (len(modified) == 0 and len(missing) == 0 and len(added) == 0)
    return {
        "ok": ok,
        "checked_files": len(expected),
        "modified": modified,
        "missing": missing,
        "added": added,
    }


def scan_python_file_anti_leakage(path: Path, is_training: bool = False) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    rel = str(path.relative_to(ROOT))

    # Token-level scan so comments/docstrings don't drown real code literals
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except tokenize.TokenError as e:
        findings.append({"severity": "WARNING", "file": rel, "line": 0, "rule": "tokenize_error", "detail": str(e)})
        tokens = []

    for tok_type, tok_str, (line_no, _), _, line_text in tokens:
        if tok_type == tokenize.COMMENT:
            continue
        if tok_type == tokenize.STRING:
            # Strip quotes safely
            stripped = tok_str.strip("rRbBuUfF").strip("'\"")
            for bad in FORBIDDEN_DATASET_TOKENS:
                if bad in stripped:
                    sev = "WARNING" if is_training else "CRITICAL"
                    rule = "training_reads_dataset_verify_loo" if is_training else "forbidden_dataset_reference"
                    findings.append({
                        "severity": sev, "file": rel, "line": line_no, "rule": rule,
                        "detail": f"Literal contains '{bad}': {line_text.strip()[:140]}",
                    })
            # Check exact hardcoded task IDs like "001".."010" in non-docstring code
            if stripped in PUBLIC_TIDS and not line_text.strip().startswith(('"""', "'''")):
                sev = "WARNING" if is_training else "CRITICAL"
                findings.append({
                    "severity": sev, "file": rel, "line": line_no, "rule": "hardcoded_task_id",
                    "detail": f"Hardcoded task ID '{stripped}': {line_text.strip()[:140]}",
                })
        elif tok_type == tokenize.NUMBER:
            try:
                val = int(tok_str)
            except ValueError:
                val = None
            if val is not None and val in PUBLIC_UNIQUE_DIMS:
                findings.append({
                    "severity": "WARNING", "file": rel, "line": line_no, "rule": "public_canvas_dim_literal",
                    "detail": f"Numeric literal {val} matches a unique public task canvas dim: {line_text.strip()[:140]}",
                })

    # Regex checks for path/filename task routing
    for idx, line in enumerate(text.splitlines(), 1):
        code_part = line.split("#", 1)[0]
        if re.search(r'\b(task_id|tid)\s*(==|!=|in)\s*[\[\(\{]?\s*["\']?(?:00[1-9]|010)', code_part) and not is_training:
            findings.append({
                "severity": "CRITICAL", "file": rel, "line": idx, "rule": "task_id_branching",
                "detail": line.strip()[:140],
            })
        if re.search(r'["\'](?:00[1-9]|010)(?:[/\\.]|["\'])', code_part) and not is_training:
            findings.append({
                "severity": "CRITICAL", "file": rel, "line": idx, "rule": "hardcoded_task_path_or_id",
                "detail": line.strip()[:140],
            })
    return findings


def scan_ts_file_anti_leakage(path: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    rel = str(path.relative_to(ROOT))
    for idx, line in enumerate(text.splitlines(), 1):
        code_part = line.split("//", 1)[0]
        for bad in FORBIDDEN_DATASET_TOKENS:
            if bad in code_part:
                # Sandbox guard checking `cmd.includes("AI4E-2026-public-png2svg")` to BLOCK access is benign
                if re.search(r'cmd\.includes\(["\']' + re.escape(bad) + r'["\']\)', code_part):
                    findings.append({
                        "severity": "INFO", "file": rel, "line": idx, "rule": "sandbox_blocklist_guard",
                        "detail": line.strip()[:140],
                    })
                else:
                    findings.append({
                        "severity": "CRITICAL", "file": rel, "line": idx, "rule": "forbidden_dataset_reference",
                        "detail": line.strip()[:140],
                    })
        if re.search(r'["\'](?:00[1-9]|010)["\']', code_part):
            findings.append({
                "severity": "CRITICAL", "file": rel, "line": idx, "rule": "hardcoded_task_id",
                "detail": line.strip()[:140],
            })
    return findings


def run_integrity_and_leakage_audit() -> dict[str, Any]:
    ds = check_dataset_integrity()
    findings: list[dict[str, Any]] = []
    scanned_files: list[str] = []

    if KIT_DIR.is_dir():
        for py in sorted(KIT_DIR.glob("*.py")):
            scanned_files.append(str(py.relative_to(ROOT)))
            findings.extend(scan_python_file_anti_leakage(py, is_training=False))
    if TRAIN_DIR.is_dir():
        for py in sorted(TRAIN_DIR.rglob("*.py")):
            scanned_files.append(str(py.relative_to(ROOT)))
            findings.extend(scan_python_file_anti_leakage(py, is_training=True))

    critical = [f for f in findings if f["severity"] == "CRITICAL"]
    warnings = [f for f in findings if f["severity"] == "WARNING"]
    return {
        "pass": ds["ok"] and len(critical) == 0,
        "dataset_integrity": ds,
        "scanned_files": scanned_files,
        "critical_count": len(critical),
        "warning_count": len(warnings),
        "critical": critical,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 2. V4-COMPATIBLE SVG COMPILER (SUPPORTS PER-CHAR `chars` PLACEMENT)
# ---------------------------------------------------------------------------

def emit_svg_v4_compat(
    W: int,
    H: int,
    prims: list[dict[str, Any]],
    texts: list[dict[str, Any]],
    out_path: Path,
) -> dict[str, int]:
    """Emit strict competition UTF-8 SVG, preferring svg_compiler_v4 if available."""
    if str(KIT_DIR) not in sys.path:
        sys.path.insert(0, str(KIT_DIR))
    try:
        import svg_compiler_v4  # type: ignore

        for fn_name in ("compile_svg_v4", "emit_svg_v4"):
            fn = getattr(svg_compiler_v4, fn_name, None)
            if callable(fn):
                res = fn(W, H, prims, texts, out_path)
                if isinstance(res, dict):
                    return res
                return {}
    except ImportError:
        pass

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" stroke="black" stroke-width="1.5" fill="none">',
    ]
    counts: collections.Counter[str] = collections.Counter()
    for p in prims:
        if p.get("deleted"):
            continue
        sem = (p.get("semantic") or "").strip()
        sem_attr = f' data-semantic-name="{sem}"' if sem in VALID_SEMANTICS else ""
        t = p["type"]
        if t == "line":
            lines.append(
                f'  <line x1="{p["x1"]:.1f}" y1="{p["y1"]:.1f}" x2="{p["x2"]:.1f}" y2="{p["y2"]:.1f}"{sem_attr}/>'
            )
        elif t == "arc":
            lines.append(
                f'  <path d="M {p["sx"]:.1f} {p["sy"]:.1f} A {p["r"]:.1f} {p["r"]:.1f} 0 {int(p["large"])} {int(p["sweep"])} {p["ex"]:.1f} {p["ey"]:.1f}"{sem_attr}/>'
            )
        elif t == "circle":
            lines.append(
                f'  <circle cx="{p["cx"]:.1f}" cy="{p["cy"]:.1f}" r="{p["r"]:.1f}"{sem_attr}/>'
            )
        counts[t] += 1

    for d in texts:
        if d.get("deleted"):
            continue
        # v4 per-character explicit geometry (contract #8)
        chars = d.get("chars")
        if isinstance(chars, list) and len(chars) > 0:
            for ch_item in chars:
                ch = str(ch_item.get("ch", ch_item.get("char", ""))).strip()
                if not ch:
                    continue
                fs = float(ch_item.get("font_size") or d.get("font_size") or 16.0)
                ang = float(ch_item.get("angle", d.get("angle", 0.0)))
                if "x" in ch_item and "y" in ch_item and "cx" not in ch_item:
                    ax, ay = float(ch_item["x"]), float(ch_item["y"])
                else:
                    cx = float(ch_item["cx"])
                    cy = float(ch_item["cy"])
                    arad = math.radians(ang)
                    ax = cx - 0.35 * fs * math.sin(arad)
                    ay = cy + 0.35 * fs * math.cos(arad)
                tr = f' transform="rotate({ang:.1f} {ax:.1f} {ay:.1f})"' if abs(ang) > 0.5 else ""
                lines.append(
                    f'  <text x="{ax:.1f}" y="{ay:.1f}" font-size="{fs:.1f}" text-anchor="middle" fill="black" stroke="none"{tr}>{html.escape(ch)}</text>'
                )
                counts["text"] += 1
            continue

        txt = (d.get("text") or "").strip()
        if not txt:
            continue
        ang = float(d.get("angle", 0.0))
        if "tight" in d and len(d["tight"]) == 4:
            tx0, ty0, tx1, ty1 = d["tight"]
            n = len(txt)
            if abs(ang) < 1e-3:
                bh = max(6.0, ty1 - ty0)
                bw_t = max(4.0, tx1 - tx0)
                fs = float(d.get("font_size") or bh * 1.15)
                step = bw_t / n
                base_y = (ty0 + ty1) / 2.0 + 0.35 * fs
                for k, ch in enumerate(txt):
                    if ch.isspace():
                        continue
                    cx = tx0 + (k + 0.5) * step
                    lines.append(
                        f'  <text x="{cx:.1f}" y="{base_y:.1f}" font-size="{fs:.1f}" text-anchor="middle" fill="black" stroke="none">{html.escape(ch)}</text>'
                    )
                    counts["text"] += 1
            else:
                bw_t = max(6.0, tx1 - tx0)
                bh = max(4.0, ty1 - ty0)
                fs = float(d.get("font_size") or bw_t * 1.15)
                step = bh / n
                base_x = (tx0 + tx1) / 2.0 + 0.35 * fs
                for k, ch in enumerate(txt):
                    if ch.isspace():
                        continue
                    cy = ty1 - (k + 0.5) * step
                    lines.append(
                        f'  <text x="{base_x:.1f}" y="{cy:.1f}" font-size="{fs:.1f}" text-anchor="middle" fill="black" stroke="none" transform="rotate({ang:.1f} {base_x:.1f} {cy:.1f})">{html.escape(ch)}</text>'
                    )
                    counts["text"] += 1
        else:
            x = float(d["x"])
            y = float(d["y"])
            fs = float(d.get("font_size", 20.0))
            tr = f' transform="rotate({ang:.1f} {x:.1f} {y:.1f})"' if abs(ang) > 0.5 else ""
            lines.append(
                f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{fs:.1f}" fill="black" stroke="none"{tr}>{html.escape(txt)}</text>'
            )
            counts["text"] += 1

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(counts)


# ---------------------------------------------------------------------------
# 3. OFFICIAL NATIVE SCORER WRAPPER
# ---------------------------------------------------------------------------

def inspect_svg_stats(svg_path: Path) -> dict[str, Any]:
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


def score_svg_official(tid: str, svg_path: Path) -> dict[str, Any]:
    cats = json.loads((DATASET / tid / "selftest" / "reference" / "categories.json").read_text(encoding="utf-8"))
    cat_map = {str(c["id"]): c["name"] for c in cats}

    env = os.environ.copy()
    env["SVG_TEXT_BROWSER"] = CHROME_BIN
    cmd = [
        str(SCORER_PY),
        str(DATASET / "selftest" / "selftest.py"),
        tid,
        str(svg_path.resolve()),
        "--native",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    score_dt = round(time.time() - t0, 2)

    m = re.search(r"reward=([0-9.eE+-]+)\s+(/\S+)", proc.stdout)
    if proc.returncode != 0 or not m:
        return {
            "ok": False,
            "tid": tid,
            "score_dt": score_dt,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-1000:],
            "stderr": proc.stderr[-1000:],
        }

    run_dir = Path(m.group(2))
    reward = json.loads((run_dir / "reward.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    prim = metrics.get("primitives", {})
    txt = metrics.get("text", {})
    rend = metrics.get("rendered_geometry", {})
    sem_per_class = metrics.get("semantic", {}).get("per_class", {})

    sem_rows = []
    hits = []
    fp_cls = []
    zero_gt_cls = []
    for cid, st in sorted(sem_per_class.items(), key=lambda kv: int(kv[0])):
        name = cat_map.get(cid, cid)
        tp = float(st.get("tp", 0.0))
        fp = float(st.get("fp", 0.0))
        fn = float(st.get("fn", 0.0))
        f1 = float(st.get("f1", 0.0))
        is_fp_only = (tp == 0.0 and fn == 0.0 and fp > 0.0)
        if is_fp_only:
            fp_cls.append(name)
        else:
            hits.append(f"{name}:{round(f1 * 100)}%")
            if f1 == 0.0:
                zero_gt_cls.append(name)
        sem_rows.append({
            "id": int(cid),
            "name": name,
            "tp": round(tp, 2),
            "fp": round(fp, 2),
            "fn": round(fn, 2),
            "precision": round(float(st.get("precision", 0.0)), 4),
            "recall": round(float(st.get("recall", 0.0)), 4),
            "f1": round(f1, 4),
            "fp_only": is_fp_only,
        })

    per_type = {}
    for ptype, pst in (prim.get("per_type") or {}).items():
        per_type[ptype] = {
            "f1": round(float(pst.get("f1", 0.0)) * 100, 2),
            "p": round(float(pst.get("precision", 0.0)) * 100, 2),
            "r": round(float(pst.get("recall", 0.0)) * 100, 2),
            "tp": round(float(pst.get("tp", 0.0)), 1),
            "fp": round(float(pst.get("fp", 0.0)), 1),
            "fn": round(float(pst.get("fn", 0.0)), 1),
        }

    return {
        "ok": True,
        "tid": tid,
        "score_dt": score_dt,
        "scorer_run_dir": str(run_dir),
        "strict_valid": int(reward.get("strict_valid", 0)),
        "strict_violations": metrics.get("strict_violations", []),
        "errors": metrics.get("errors", []),
        "format_warnings_count": len(metrics.get("format_warnings", [])),
        "excluded_geometry_count": len(metrics.get("excluded_geometry", [])),
        "ignored_invisible_count": int(metrics.get("ignored_invisible_count", 0)),
        "total": round(float(reward.get("reward", 0.0)) * 100, 2),
        "prim": round(float(reward.get("primitive_f1", 0.0)) * 100, 2),
        "sem": round(float(reward.get("semantic_macro_f1", 0.0)) * 100, 2),
        "rend": round(float(reward.get("geometry_rendered_f1", 0.0)) * 100, 2),
        "text": round(float(reward.get("text_f1", 0.0)) * 100, 2),
        "prim_detail": {
            "p": round(float(prim.get("precision", 0.0)) * 100, 2),
            "r": round(float(prim.get("recall", 0.0)) * 100, 2),
            "tp": round(float(prim.get("tp", 0.0)), 1),
            "fp": round(float(prim.get("fp", 0.0)), 1),
            "fn": round(float(prim.get("fn", 0.0)), 1),
            "per_type": per_type,
        },
        "sem_detail": {
            "fp_cls": fp_cls,
            "zero_gt_cls": zero_gt_cls,
            "hits": hits,
            "per_class": sem_rows,
        },
        "rend_detail": {
            "p": round(float(rend.get("precision", 0.0)) * 100, 2),
            "r": round(float(rend.get("recall", 0.0)) * 100, 2),
            "pred_px": rend.get("pred_pixels"),
            "gt_px": rend.get("gt_pixels"),
        },
        "text_detail": {
            "p": round(float(txt.get("precision", 0.0)) * 100, 2),
            "r": round(float(txt.get("recall", 0.0)) * 100, 2),
            "tp": txt.get("tp"),
            "fp": txt.get("fp"),
            "fn": txt.get("fn"),
            "unmatched_ref_sample": txt.get("unmatched_reference", [])[:12],
            "unmatched_pred_sample": txt.get("unmatched_prediction", [])[:12],
        },
        "svg_stats": inspect_svg_stats(svg_path),
    }


# ---------------------------------------------------------------------------
# 4. TASK EXECUTION MODES (ABLATIONS + FULL PIPELINES)
# ---------------------------------------------------------------------------

def _prep_task_workspace(ws: Path, tid: str) -> Path:
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "input").mkdir(parents=True, exist_ok=True)
    (ws / "work").mkdir(parents=True, exist_ok=True)
    src_img = DATASET / tid / "input" / "drawing.png"
    dst_img = ws / "input" / "drawing.png"
    dst_img.symlink_to(src_img)
    return dst_img


def _prims_from_raw(lines, arcs, circles, prim_bbox_fn) -> list[dict[str, Any]]:
    prims: list[dict[str, Any]] = []
    for x1, y1, x2, y2 in lines:
        p = {
            "id": len(prims), "type": "line",
            "x1": round(float(x1), 1), "y1": round(float(y1), 1),
            "x2": round(float(x2), 1), "y2": round(float(y2), 1),
            "length": round(math.hypot(x2 - x1, y2 - y1), 1),
        }
        p["bbox"] = [round(v, 1) for v in prim_bbox_fn(p)]
        prims.append(p)
    for a in arcs:
        p = {
            "id": len(prims), "type": "arc",
            "cx": round(float(a["cx"]), 1), "cy": round(float(a["cy"]), 1),
            "r": round(float(a["r"]), 1),
            "a0": round(float(a["a0"]), 4), "a1": round(float(a["a1"]), 4),
            "span_deg": round(float(a["span_deg"]), 1),
            "large": int(a["large"]), "sweep": int(a["sweep"]),
            "sx": round(float(a["sx"]), 1), "sy": round(float(a["sy"]), 1),
            "ex": round(float(a["ex"]), 1), "ey": round(float(a["ey"]), 1),
        }
        p["bbox"] = [round(v, 1) for v in prim_bbox_fn(p)]
        prims.append(p)
    for cx, cy, r in circles:
        p = {
            "id": len(prims), "type": "circle",
            "cx": round(float(cx), 1), "cy": round(float(cy), 1), "r": round(float(r), 1),
        }
        p["bbox"] = [round(v, 1) for v in prim_bbox_fn(p)]
        prims.append(p)
    return prims


def _ensure_v3_cache_for_task(tid: str, need_vec: bool = False) -> Path:
    cdir = CACHE_V3_DIR / tid
    ocr_json = cdir / "work" / "ocr_texts.json"
    tmask_p = cdir / "work" / "text_mask.png"
    prims_json = cdir / "work" / "primitives.json"

    if str(KIT_DIR) not in sys.path:
        sys.path.insert(0, str(KIT_DIR))
    import ocr_tool  # type: ignore
    import vectorize_tool  # type: ignore

    if not (ocr_json.is_file() and tmask_p.is_file()):
        _prep_task_workspace(cdir, tid)
        ocr_tool.run_cad_ocr(cwd=cdir, image_path="input/drawing.png")
    if need_vec and not prims_json.is_file():
        vectorize_tool.run_cad_vectorize(cwd=cdir, image_path="input/drawing.png", use_ocr_mask=True)
    return cdir


def run_task_inprocess(
    mode: str,
    tid: str,
    ws: Path,
    svg_out: Path,
    reuse_v3_cache: bool = False,
    use_v4_ocr: bool = False,
    use_v4_vec: bool = False,
) -> dict[str, Any]:
    if str(KIT_DIR) not in sys.path:
        sys.path.insert(0, str(KIT_DIR))

    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import ocr_tool  # type: ignore
    import vectorize_tool  # type: ignore

    img_p = _prep_task_workspace(ws, tid)
    img_bgr = cv2.imread(str(img_p))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    t_total_start = time.time()
    stage_dt: dict[str, float] = {}
    dtype = "unknown"
    extra_meta: dict[str, Any] = {}

    if mode == "v3":
        t0 = time.time()
        ocr_tool.run_cad_ocr(cwd=ws, image_path="input/drawing.png")
        stage_dt["ocr"] = round(time.time() - t0, 2)
        t0 = time.time()
        vres = vectorize_tool.run_cad_vectorize(cwd=ws, image_path="input/drawing.png", use_ocr_mask=True)
        stage_dt["vec_sem"] = round(time.time() - t0, 2)
        dtype = vres.get("geo_meta", {}).get("drawing_type", "unknown")
        shutil.copy2(ws / "work" / "draft.svg", svg_out)
        # Populate cache too
        cdir = CACHE_V3_DIR / tid
        if not (cdir / "work" / "primitives.json").is_file():
            (cdir / "work").mkdir(parents=True, exist_ok=True)
            for fn in ("ocr_texts.json", "text_mask.png", "primitives.json"):
                if (ws / "work" / fn).is_file():
                    shutil.copy2(ws / "work" / fn, cdir / "work" / fn)

    elif mode == "ocr":
        import ocr_v4  # type: ignore

        ocr_fn = getattr(ocr_v4, "run_cad_ocr_v4", None) or getattr(ocr_v4, "run_cad_ocr", None)
        if ocr_fn is None:
            raise RuntimeError("ocr_v4.py missing run_cad_ocr_v4 / run_cad_ocr")
        t0 = time.time()
        ores = ocr_fn(cwd=ws, image_path="input/drawing.png")
        stage_dt["ocr_v4"] = round(time.time() - t0, 2)
        extra_meta["ocr_res"] = {k: ores.get(k) for k in ("total_texts", "horizontal_count", "vertical_count", "low_confidence_count", "used_cuda")}

        t0 = time.time()
        vres = vectorize_tool.run_cad_vectorize(cwd=ws, image_path="input/drawing.png", use_ocr_mask=True)
        stage_dt["vec_sem_v3"] = round(time.time() - t0, 2)
        dtype = vres.get("geo_meta", {}).get("drawing_type", "unknown")

        prims = json.loads((ws / "work" / "primitives.json").read_text(encoding="utf-8"))["primitives"]
        texts = json.loads((ws / "work" / "ocr_texts.json").read_text(encoding="utf-8")).get("texts", [])
        emit_svg_v4_compat(W, H, prims, texts, svg_out)

    elif mode == "vec":
        import vectorize_v4  # type: ignore

        if use_v4_ocr:
            import ocr_v4  # type: ignore
            ocr_fn = getattr(ocr_v4, "run_cad_ocr_v4", None) or getattr(ocr_v4, "run_cad_ocr")
            t0 = time.time()
            ocr_fn(cwd=ws, image_path="input/drawing.png")
            stage_dt["ocr_v4"] = round(time.time() - t0, 2)
        elif reuse_v3_cache:
            cdir = _ensure_v3_cache_for_task(tid, need_vec=False)
            shutil.copy2(cdir / "work" / "ocr_texts.json", ws / "work" / "ocr_texts.json")
            shutil.copy2(cdir / "work" / "text_mask.png", ws / "work" / "text_mask.png")
            stage_dt["ocr_v3_cached"] = 0.0
        else:
            t0 = time.time()
            ocr_tool.run_cad_ocr(cwd=ws, image_path="input/drawing.png")
            stage_dt["ocr_v3"] = round(time.time() - t0, 2)

        ocr_texts = json.loads((ws / "work" / "ocr_texts.json").read_text(encoding="utf-8")).get("texts", [])
        tmask = cv2.imread(str(ws / "work" / "text_mask.png"), cv2.IMREAD_GRAYSCALE) > 127

        t0 = time.time()
        lines, arcs, circles = vectorize_v4.extract_primitives_v4(gray, tmask)
        stage_dt["vec_v4"] = round(time.time() - t0, 2)

        prims = _prims_from_raw(lines, arcs, circles, vectorize_tool._prim_bbox)
        t0 = time.time()
        _clusters, geo_meta = vectorize_tool._build_clusters_v3(prims, img_bgr, W, H, ocr_texts)
        stage_dt["sem_v3"] = round(time.time() - t0, 2)
        dtype = geo_meta.get("drawing_type", "unknown")
        extra_meta["prim_counts"] = {"line": len(lines), "arc": len(arcs), "circle": len(circles)}
        emit_svg_v4_compat(W, H, prims, ocr_texts, svg_out)

    elif mode == "sem":
        import semantic_v4  # type: ignore

        # 1. OCR
        if use_v4_ocr:
            import ocr_v4  # type: ignore
            ocr_fn = getattr(ocr_v4, "run_cad_ocr_v4", None) or getattr(ocr_v4, "run_cad_ocr")
            t0 = time.time()
            ocr_fn(cwd=ws, image_path="input/drawing.png")
            stage_dt["ocr_v4"] = round(time.time() - t0, 2)
        elif reuse_v3_cache and not use_v4_vec:
            cdir = _ensure_v3_cache_for_task(tid, need_vec=True)
            for fn in ("ocr_texts.json", "text_mask.png", "primitives.json"):
                shutil.copy2(cdir / "work" / fn, ws / "work" / fn)
            stage_dt["ocr_vec_v3_cached"] = 0.0
        elif reuse_v3_cache:
            cdir = _ensure_v3_cache_for_task(tid, need_vec=False)
            shutil.copy2(cdir / "work" / "ocr_texts.json", ws / "work" / "ocr_texts.json")
            shutil.copy2(cdir / "work" / "text_mask.png", ws / "work" / "text_mask.png")
            stage_dt["ocr_v3_cached"] = 0.0
        else:
            t0 = time.time()
            ocr_tool.run_cad_ocr(cwd=ws, image_path="input/drawing.png")
            stage_dt["ocr_v3"] = round(time.time() - t0, 2)

        ocr_texts = json.loads((ws / "work" / "ocr_texts.json").read_text(encoding="utf-8")).get("texts", [])
        tmask = cv2.imread(str(ws / "work" / "text_mask.png"), cv2.IMREAD_GRAYSCALE) > 127

        # 2. Primitives (clean, stripped of any prior semantic labels)
        if use_v4_vec:
            import vectorize_v4  # type: ignore
            t0 = time.time()
            lines, arcs, circles = vectorize_v4.extract_primitives_v4(gray, tmask)
            stage_dt["vec_v4"] = round(time.time() - t0, 2)
            prims = _prims_from_raw(lines, arcs, circles, vectorize_tool._prim_bbox)
        elif (ws / "work" / "primitives.json").is_file():
            prims = json.loads((ws / "work" / "primitives.json").read_text(encoding="utf-8"))["primitives"]
            for p in prims:
                p.pop("semantic", None)
                p.pop("cluster_id", None)
                p.pop("deleted", None)
        else:
            t0 = time.time()
            vectorize_tool.run_cad_vectorize(cwd=ws, image_path="input/drawing.png", use_ocr_mask=True)
            stage_dt["vec_v3"] = round(time.time() - t0, 2)
            prims = json.loads((ws / "work" / "primitives.json").read_text(encoding="utf-8"))["primitives"]
            for p in prims:
                p.pop("semantic", None)
                p.pop("cluster_id", None)
                p.pop("deleted", None)

        # 3. semantic_v4
        fn = semantic_v4.predict_semantics_v4
        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {}
        if "drawing_type" in sig.parameters:
            kwargs["drawing_type"] = "auto"
        if "tmask" in sig.parameters:
            kwargs["tmask"] = tmask
        t0 = time.time()
        sres = fn(prims, img_bgr, ocr_texts, **kwargs)
        stage_dt["sem_v4"] = round(time.time() - t0, 2)

        auto_labels = sres.get("auto_labels", {})
        for pid, sem in auto_labels.items():
            idx = int(pid)
            if 0 <= idx < len(prims):
                prims[idx]["semantic"] = sem
        geo_meta = sres.get("geo_meta", {})
        dtype = geo_meta.get("drawing_subtype") or geo_meta.get("drawing_type") or "unknown"
        audit_pkt = sres.get("audit_packet") or {}
        extra_meta["audit_packet_ok"] = bool(
            isinstance(audit_pkt, dict)
            and "class_summaries" in audit_pkt
            and "uncertain_clusters" in audit_pkt
        )
        extra_meta["uncertain_clusters_count"] = len(audit_pkt.get("uncertain_clusters", []))
        extra_meta["auto_labeled_prims"] = len(auto_labels)
        emit_svg_v4_compat(W, H, prims, ocr_texts, svg_out)

    else:
        raise ValueError(f"Unsupported in-process mode: {mode}")

    total_dt = round(time.time() - t_total_start, 2)
    return {
        "ok": True,
        "dt": total_dt,
        "stage_dt": stage_dt,
        "dtype": dtype,
        "cost_usd": 0.0,
        "tokens": {},
        "extra": extra_meta,
    }


def run_task_pipeline_subprocess(
    mode: str,
    tid: str,
    ws: Path,
    svg_out: Path,
    ocr_ver: str = "auto",
    vec_ver: str = "auto",
    sem_ver: str = "auto",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    pipeline_py = KIT_DIR / "pipeline_v4.py"
    if not pipeline_py.is_file():
        return {"ok": False, "error": f"pipeline_v4.py not found at {pipeline_py}"}

    img_p = DATASET / tid / "input" / "drawing.png"
    work_dir = ws / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_json = ws / "pipeline_summary.json"
    svg_out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(TOOLS_PY),
        str(pipeline_py),
        str(img_p),
        str(svg_out),
        "--no-vlm" if mode == "offline" else "--vlm",
        "--work-dir", str(work_dir),
        "--ocr-ver", ocr_ver,
        "--vec-ver", vec_ver,
        "--sem-ver", sem_ver,
        "--summary-json", str(summary_json),
    ]
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.time()
    proc = subprocess.run(cmd, env=build_tools_env(), capture_output=True, text=True)
    dt = round(time.time() - t0, 2)

    if proc.returncode != 0 or not svg_out.is_file():
        return {
            "ok": False,
            "dt": dt,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-1500:],
            "stderr": proc.stderr[-1500:],
            "error": f"pipeline_v4 failed rc={proc.returncode}, svg_exists={svg_out.is_file()}",
        }

    # Parse telemetry from summary_json or last JSON line of stdout
    telemetry: dict[str, Any] = {}
    if summary_json.is_file():
        try:
            telemetry = json.loads(summary_json.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not telemetry:
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    telemetry = json.loads(line)
                    break
                except Exception:
                    pass

    # Extract latency, dtype, tokens, cost gracefully across likely field names
    stage_dt = telemetry.get("stage_timings") or telemetry.get("timings") or telemetry.get("stage_dt") or {}
    vlm_tel = telemetry.get("vlm") or telemetry.get("vlm_telemetry") or {}
    cost_usd = float(
        vlm_tel.get("cost_usd", telemetry.get("cost_usd", vlm_tel.get("estimated_cost_usd", 0.0))) or 0.0
    )
    tokens = {
        "input": vlm_tel.get("input_tokens", vlm_tel.get("prompt_tokens", 0)),
        "output": vlm_tel.get("output_tokens", vlm_tel.get("completion_tokens", 0)),
        "calls": vlm_tel.get("calls", vlm_tel.get("total_calls", 0)),
        "retries": vlm_tel.get("retries", 0),
        "errors": vlm_tel.get("errors", 0),
    }
    geo_meta = telemetry.get("geo_meta") or {}
    dtype = (
        telemetry.get("drawing_subtype")
        or geo_meta.get("drawing_subtype")
        or telemetry.get("drawing_type")
        or geo_meta.get("drawing_type")
        or "unknown"
    )
    return {
        "ok": True,
        "dt": dt,
        "stage_dt": stage_dt,
        "dtype": dtype,
        "cost_usd": round(cost_usd, 6),
        "tokens": tokens,
        "telemetry": telemetry,
    }


# ---------------------------------------------------------------------------
# 5. REPORTING & AGGREGATION
# ---------------------------------------------------------------------------

def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def _fmt_delta(val: float, base: float) -> str:
    d = val - base
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.2f}"


def generate_markdown_report(
    run_name: str,
    mode: str,
    rows: list[dict[str, Any]],
    v3_base: dict[str, dict[str, Any]],
    audit: dict[str, Any] | None,
) -> str:
    scored = [r for r in rows if r.get("score", {}).get("ok")]
    tids = [r["tid"] for r in scored]

    def base_mean(key: str) -> float:
        return _mean([float(v3_base[t][key]) for t in tids if t in v3_base])

    cur_total = _mean([r["score"]["total"] for r in scored])
    cur_prim = _mean([r["score"]["prim"] for r in scored])
    cur_sem = _mean([r["score"]["sem"] for r in scored])
    cur_rend = _mean([r["score"]["rend"] for r in scored])
    cur_text = _mean([r["score"]["text"] for r in scored])
    cur_dt = _mean([float(r["run"].get("dt", 0.0)) for r in scored])
    cur_cost = round(sum(float(r["run"].get("cost_usd", 0.0)) for r in scored) / max(1, len(scored)), 5)
    strict_pass = sum(1 for r in scored if r["score"]["strict_valid"] == 1)
    total_fp_cls = sum(len(r["score"]["sem_detail"]["fp_cls"]) for r in scored)

    ordered = sorted(r["score"]["total"] for r in scored)
    b_total = base_mean("total")
    b_prim = base_mean("prim")
    b_sem = base_mean("sem")
    b_rend = base_mean("rend")
    b_text = base_mean("text")
    b_dt = base_mean("dt")
    b_fp_cls = sum(len(v3_base[t].get("fp_cls", [])) for t in tids if t in v3_base)

    md: list[str] = [
        f"# PNG2SVG v4 Verification Report — `{run_name}` (`--mode {mode}`)",
        "",
        "## Headline Summary (Official `selftest.py --native`)",
        f"- **Minimum** {min(ordered, default=0):.2f} | **Bottom four mean** {_mean(ordered[:4]):.2f}",
        f"- **Tasks Scored**: {len(scored)}/{len(rows)} | **Strict Valid**: {strict_pass}/{len(scored)} (0 violations required)",
        f"- **Audit Status**: {'PASS' if (audit and audit['pass']) else ('SKIPPED' if audit is None else 'FAIL')}",
        "",
        "| Metric | v3 Baseline | Current Run | Delta (v4 - v3) |",
        "|---|---:|---:|---:|",
        f"| **Total Score** | {b_total:.2f} | **{cur_total:.2f}** | **{_fmt_delta(cur_total, b_total)}** |",
        f"| Primitive F1 (40%) | {b_prim:.2f}% | {cur_prim:.2f}% | {_fmt_delta(cur_prim, b_prim)} |",
        f"| Semantic Macro F1 (30%) | {b_sem:.2f}% | {cur_sem:.2f}% | {_fmt_delta(cur_sem, b_sem)} |",
        f"| Rendered Geo F1 (20%) | {b_rend:.2f}% | {cur_rend:.2f}% | {_fmt_delta(cur_rend, b_rend)} |",
        f"| Text F1 (10%) | {b_text:.2f}% | {cur_text:.2f}% | {_fmt_delta(cur_text, b_text)} |",
        f"| Mean Latency (s/img) | {b_dt:.2f}s | {cur_dt:.2f}s | {_fmt_delta(cur_dt, b_dt)}s |",
        f"| Mean Cost ($/img) | $0.00000 | ${cur_cost:.5f} | — |",
        f"| Total FP-Only Classes | {b_fp_cls} | {total_fp_cls} | {total_fp_cls - b_fp_cls:+d} |",
        "",
        "## Per-Task Breakdown",
        "| Task | Type | Total (Δ) | Prim (Δ) | Sem (Δ) | Rend (Δ) | Text (Δ) | Strict | FP Classes | Time | Cost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]

    for r in rows:
        tid = r["tid"]
        b = v3_base.get(tid, {})
        run = r.get("run", {})
        sc = r.get("score", {})
        if not sc.get("ok"):
            err = run.get("error") or sc.get("stderr") or "FAILED"
            md.append(f"| `{tid}` | {run.get('dtype', '?')} | FAIL | — | — | — | — | 0 | `{str(err)[:60]}` | {run.get('dt', 0):.1f}s | — |")
            continue
        fp_str = ", ".join(sc["sem_detail"]["fp_cls"]) if sc["sem_detail"]["fp_cls"] else "none"
        cost_s = f"${run.get('cost_usd', 0.0):.4f}" if run.get("cost_usd", 0.0) > 0 else "$0"
        md.append(
            f"| `{tid}` | {run.get('dtype', '?')} "
            f"| **{sc['total']:.2f}** ({_fmt_delta(sc['total'], b.get('total', 0))}) "
            f"| {sc['prim']:.2f} ({_fmt_delta(sc['prim'], b.get('prim', 0))}) "
            f"| {sc['sem']:.2f} ({_fmt_delta(sc['sem'], b.get('sem', 0))}) "
            f"| {sc['rend']:.2f} ({_fmt_delta(sc['rend'], b.get('rend', 0))}) "
            f"| {sc['text']:.2f} ({_fmt_delta(sc['text'], b.get('text', 0))}) "
            f"| {sc['strict_valid']} | {fp_str} | {run.get('dt', 0):.1f}s | {cost_s} |"
        )

    # Compare vs v3+Pi DeepSeek A/B if 001/004/008 are in scope and mode in (full, pi, offline)
    pi_overlap = [r for r in scored if r["tid"] in V3_PI_DEEPSEEK_REF]
    if pi_overlap and mode in ("offline", "full", "pi"):
        md.extend(["", "## Comparison vs v3+Pi DeepSeek A/B (`001`, `004`, `008`)", "| Task | v3 Offline | v3+Pi DeepSeek | Current v4 | Δ vs v3+Pi |", "|---|---:|---:|---:|---:|"])
        for r in pi_overlap:
            tid = r["tid"]
            ref_pi = V3_PI_DEEPSEEK_REF[tid]
            md.append(
                f"| `{tid}` | {v3_base[tid]['total']:.2f} | {ref_pi:.2f} | **{r['score']['total']:.2f}** | **{_fmt_delta(r['score']['total'], ref_pi)}** |"
            )

    # Per-type primitive summary
    md.extend(["", "## Primitive Breakdown by Type (LINE / ARC / CIRCLE)", "| Task | LINE F1 (P/R) | ARC F1 (P/R) | CIRCLE F1 (P/R) | Stage Timings |", "|---|---|---|---|---|"])
    for r in scored:
        pt = r["score"]["prim_detail"]["per_type"]
        def _pt(k: str) -> str:
            if k not in pt:
                return "—"
            d = pt[k]
            return f"{d['f1']:.1f}% ({d['p']:.0f}/{d['r']:.0f})"
        md.append(f"| `{r['tid']}` | {_pt('LINE')} | {_pt('ARC')} | {_pt('CIRCLE')} | `{r['run'].get('stage_dt', {})}` |")

    # Semantic per-class & FP audit
    md.extend(["", "## Semantic Class Hits & FP-Class Audit"])
    for r in scored:
        sd = r["score"]["sem_detail"]
        fp_tag = f" **FP-CLASSES: {sd['fp_cls']}**" if sd["fp_cls"] else " FP-CLASSES: none"
        md.append(f"- **`{r['tid']}`** (`{r['run'].get('dtype')}`, Sem={r['score']['sem']:.2f}%):{fp_tag}")
        md.append(f"  - GT hits: {', '.join(sd['hits'])}")

    # Text diagnostics (especially helpful for @ocr-text)
    if mode in ("ocr", "offline", "full", "v3"):
        md.extend(["", "## Text Diagnostics (Worst Recall / Unmatched Samples)"])
        for r in sorted(scored, key=lambda x: x["score"]["text"]):
            td = r["score"]["text_detail"]
            md.append(
                f"- **`{r['tid']}`**: Text F1={r['score']['text']:.2f}% (P={td['p']:.1f}%, R={td['r']:.1f}%, TP={td['tp']}, FP={td['fp']}, FN={td['fn']})"
            )
            def _fmt_ch(x: Any) -> str:
                if not isinstance(x, dict):
                    return str(x)
                ch = x.get("text", x.get("char", "?"))
                anc = x.get("anchor")
                if isinstance(anc, list) and len(anc) == 2:
                    xy = f"{int(round(anc[0]))},{int(round(anc[1]))}"
                else:
                    xy = f"{int(x.get('x', 0))},{int(x.get('y', 0))}"
                em = x.get("em")
                ang = x.get("angle")
                extra = f",em={em:.0f}" if isinstance(em, (int, float)) else ""
                if isinstance(ang, (int, float)) and abs(ang) > 1:
                    extra += f",a={ang:.0f}"
                return f"{ch}@({xy}{extra})"

            if td["unmatched_ref_sample"]:
                ref_s = ", ".join(_fmt_ch(x) for x in td["unmatched_ref_sample"][:10])
                md.append(f"  - Unmatched GT sample: `{ref_s}`")
            if td["unmatched_pred_sample"]:
                pred_s = ", ".join(_fmt_ch(x) for x in td["unmatched_pred_sample"][:10])
                md.append(f"  - Unmatched Pred sample: `{pred_s}`")

    # Anti-leakage & integrity audit section
    if audit is not None:
        ds = audit["dataset_integrity"]
        md.extend([
            "",
            "## Anti-Leakage & Dataset Integrity Audit",
            f"- **Overall**: **{'PASS' if audit['pass'] else 'FAIL'}**",
            f"- **Dataset SHA256 (`AI4E-2026-public-png2svg/`)**: {'PASS' if ds['ok'] else 'FAIL'} ({ds.get('checked_files', 0)} files verified; mod={len(ds.get('modified', []))}, miss={len(ds.get('missing', []))}, add={len(ds.get('added', []))})",
            f"- **Code Audit**: {len(audit['scanned_files'])} files scanned | critical={audit['critical_count']} | warnings={audit['warning_count']}",
        ])
        for f in audit["critical"][:20]:
            md.append(f"  - **[CRITICAL]** `{f['file']}:{f['line']}` ({f['rule']}): `{f['detail']}`")
        for f in audit["warnings"][:20]:
            md.append(f"  - **[WARNING]** `{f['file']}:{f['line']}` ({f['rule']}): `{f['detail']}`")

    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="PNG2SVG v4 Independent Benchmark & Anti-Leakage Harness")
    ap.add_argument("--mode", required=True, choices=["audit", "v3", "ocr", "vec", "sem", "offline", "full"])
    ap.add_argument("--tasks", default=",".join(ALL_TASKS), help="Comma-separated 3-digit task IDs (default: 001..010)")
    ap.add_argument("--run-name", help="Output folder under experiments/results/ (default: v4_<mode>)")
    ap.add_argument("--reuse-v3-cache", action="store_true", help="Reuse cached v3 OCR/vec outputs for isolated vec/sem ablations")
    ap.add_argument("--use-v4-ocr", action="store_true", help="In vec/sem ablation mode, use ocr_v4 instead of v3 ocr_tool")
    ap.add_argument("--use-v4-vec", action="store_true", help="In sem ablation mode, use vectorize_v4 instead of v3 vectorize_tool")
    ap.add_argument("--ocr-ver", default="auto", choices=["auto", "v4", "v3"], help="Passed to pipeline_v4.py")
    ap.add_argument("--vec-ver", default="auto", choices=["auto", "v4", "v3"], help="Passed to pipeline_v4.py")
    ap.add_argument("--sem-ver", default="auto", choices=["auto", "v4", "v3"], help="Passed to pipeline_v4.py")
    ap.add_argument("--score-workers", type=int, default=3, help="Parallel workers for official selftest.py scoring")
    ap.add_argument("--skip-audit", action="store_true", help="Skip dataset integrity & anti-leakage check")
    args = ap.parse_args()

    audit = None if args.skip_audit else run_integrity_and_leakage_audit()
    if audit is not None:
        ds = audit["dataset_integrity"]
        print(
            f"[AUDIT] pass={audit['pass']} | dataset_sha={ds['ok']} ({ds.get('checked_files', 0)} files) "
            f"| critical={audit['critical_count']} warnings={audit['warning_count']}"
        )
        for f in audit["critical"]:
            print(f"  [CRITICAL] {f['file']}:{f['line']} ({f['rule']}): {f['detail']}")
        if args.mode == "audit":
            for f in audit["warnings"]:
                print(f"  [WARNING]  {f['file']}:{f['line']} ({f['rule']}): {f['detail']}")
            sys.exit(0 if audit["pass"] else 1)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    run_name = args.run_name or f"v4_{args.mode}"
    out_dir = RESULTS_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = out_dir / "svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir / "work"
    work_root.mkdir(parents=True, exist_ok=True)

    v3_base = load_v3_baseline()
    rows: list[dict[str, Any]] = []

    # Step 1: Generate SVGs sequentially (keeps GPU/CPU latency measurements clean & avoids CUDA OOM)
    for tid in tasks:
        svg_out = svg_dir / f"{tid}.svg"
        task_ws = work_root / tid
        print(f"[{args.mode}] Running task {tid}...", flush=True)
        try:
            if args.mode in ("v3", "ocr", "vec", "sem"):
                run_res = run_task_inprocess(
                    mode=args.mode,
                    tid=tid,
                    ws=task_ws,
                    svg_out=svg_out,
                    reuse_v3_cache=args.reuse_v3_cache,
                    use_v4_ocr=args.use_v4_ocr,
                    use_v4_vec=args.use_v4_vec,
                )
            elif args.mode in ("offline", "full"):
                run_res = run_task_pipeline_subprocess(
                    mode=args.mode,
                    tid=tid,
                    ws=task_ws,
                    svg_out=svg_out,
                    ocr_ver=args.ocr_ver,
                    vec_ver=args.vec_ver,
                    sem_ver=args.sem_ver,
                )
            else:
                raise ValueError(f"Unknown mode: {args.mode}")
        except Exception as e:
            import traceback
            run_res = {"ok": False, "dt": 0.0, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1000:]}
        print(f"  -> ok={run_res.get('ok')} dt={run_res.get('dt')}s dtype={run_res.get('dtype')} stage={run_res.get('stage_dt')}", flush=True)
        rows.append({"tid": tid, "svg": str(svg_out), "run": run_res, "score": {}})

    # Step 2: Score all generated SVGs with official selftest.py --native
    to_score = [r for r in rows if r["run"].get("ok") and Path(r["svg"]).is_file()]
    print(f"[{args.mode}] Scoring {len(to_score)} SVGs via official selftest.py --native (workers={args.score_workers})...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.score_workers)) as ex:
        fut_map = {ex.submit(score_svg_official, r["tid"], Path(r["svg"])): r for r in to_score}
        for fut in concurrent.futures.as_completed(fut_map):
            r = fut_map[fut]
            r["score"] = fut.result()
            sc = r["score"]
            if sc.get("ok"):
                b = v3_base.get(r["tid"], {})
                print(
                    f"  SCORE {r['tid']}: total={sc['total']:.2f} ({_fmt_delta(sc['total'], b.get('total', 0))}) "
                    f"| prim={sc['prim']:.2f} ({_fmt_delta(sc['prim'], b.get('prim', 0))}) "
                    f"| sem={sc['sem']:.2f} ({_fmt_delta(sc['sem'], b.get('sem', 0))}) "
                    f"| rend={sc['rend']:.2f} | text={sc['text']:.2f} ({_fmt_delta(sc['text'], b.get('text', 0))}) "
                    f"| strict={sc['strict_valid']} | fp_cls={sc['sem_detail']['fp_cls']}",
                    flush=True,
                )
            else:
                print(f"  SCORE {r['tid']}: FAILED ({sc.get('stderr', '')[:200]})", flush=True)

    # Step 3: Write structured JSON + Markdown report
    scored = [r for r in rows if r.get("score", {}).get("ok")]
    tids = [r["tid"] for r in scored]
    summary = {
        "run_name": run_name,
        "mode": args.mode,
        "tasks_requested": tasks,
        "tasks_scored": len(scored),
        "strict_valid_count": sum(1 for r in scored if r["score"]["strict_valid"] == 1),
        "min_total": min((r["score"]["total"] for r in scored), default=None),
        "bottom4_total": _mean(sorted(r["score"]["total"] for r in scored)[:4]),
        "mean_total": _mean([r["score"]["total"] for r in scored]),
        "mean_prim": _mean([r["score"]["prim"] for r in scored]),
        "mean_sem": _mean([r["score"]["sem"] for r in scored]),
        "mean_rend": _mean([r["score"]["rend"] for r in scored]),
        "mean_text": _mean([r["score"]["text"] for r in scored]),
        "mean_dt": _mean([float(r["run"].get("dt", 0.0)) for r in scored]),
        "mean_cost_usd": round(sum(float(r["run"].get("cost_usd", 0.0)) for r in scored) / max(1, len(scored)), 6),
        "total_fp_classes": sum(len(r["score"]["sem_detail"]["fp_cls"]) for r in scored),
        "v3_baseline_subset": {
            "mean_total": _mean([float(v3_base[t]["total"]) for t in tids if t in v3_base]),
            "mean_prim": _mean([float(v3_base[t]["prim"]) for t in tids if t in v3_base]),
            "mean_sem": _mean([float(v3_base[t]["sem"]) for t in tids if t in v3_base]),
            "mean_rend": _mean([float(v3_base[t]["rend"]) for t in tids if t in v3_base]),
            "mean_text": _mean([float(v3_base[t]["text"]) for t in tids if t in v3_base]),
            "mean_dt": _mean([float(v3_base[t]["dt"]) for t in tids if t in v3_base]),
        },
        "audit": audit,
        "results": rows,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md = generate_markdown_report(run_name, args.mode, rows, v3_base, audit)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    bsub = summary["v3_baseline_subset"]
    print(
        f"\n=== SUMMARY [{run_name}] ({len(scored)}/{len(tasks)} tasks, strict={summary['strict_valid_count']}/{len(scored)}) ===\n"
        f"Total: {summary['mean_total']:.2f} ({_fmt_delta(summary['mean_total'], bsub['mean_total'])}) | "
        f"Prim: {summary['mean_prim']:.2f} ({_fmt_delta(summary['mean_prim'], bsub['mean_prim'])}) | "
        f"Sem: {summary['mean_sem']:.2f} ({_fmt_delta(summary['mean_sem'], bsub['mean_sem'])}) | "
        f"Rend: {summary['mean_rend']:.2f} ({_fmt_delta(summary['mean_rend'], bsub['mean_rend'])}) | "
        f"Text: {summary['mean_text']:.2f} ({_fmt_delta(summary['mean_text'], bsub['mean_text'])}) | "
        f"dt: {summary['mean_dt']:.2f}s | cost: ${summary['mean_cost_usd']:.5f} | fp_cls: {summary['total_fp_classes']}\n"
        f"Report: {out_dir / 'report.md'}"
    )


if __name__ == "__main__":
    main()
