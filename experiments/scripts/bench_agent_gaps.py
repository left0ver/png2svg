"""Post-score analysis of the public benchmark, never imported by inference.

Count the FN contribution of unmatched reference primitives using the official
semantic reducer. All returned values are aggregate measures. No prediction,
geometry, edit list or data for the solver is produced.
Run with .venv-scorer on the same evaluator package as selftest.py --native.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import bench_v4
from bench_agent import digest


def count_gaps(folder, prediction, expected):
    tests = folder / "selftest"
    cfg = runpy.run_path(str(tests / "scorer/score.py"))["core"]
    cfg.REF_DIR = tests / "reference"
    if digest(Path(cfg.__file__)) != digest(tests / "scorer/svg_scorer_core.py"):
        raise ValueError("Mixed scorer versions")
    raw = prediction.read_text()
    root = ET.fromstring(raw)
    if cfg.check_svg_strict(root, raw):
        raise ValueError("Expected a compliant prediction")
    cfg.resolve_stylesheets(root)
    names = cfg.load_name_to_id()
    by_id = {str(code): name for name, code in names.items()}
    if cfg.remove_unsupported_geometry(root) or cfg.check_visibility(root)[1]:
        raise ValueError("Excluded geometry")
    pred, _, errors, _ = cfg.parse_prediction(root, names)
    if errors:
        raise ValueError("Unparsed geometry")
    ref, _ = cfg.load_gt()
    pg = cfg.normalize_geometry(pred)
    gg = cfg.normalize_geometry(ref)
    pairs = cfg.match_prims(pg, gg, cfg.TAU)
    geometry = cfg.primitive_metrics(pg, gg, pairs)
    semantic = cfg.semantic_coverage_metrics(pred, ref, pg, gg, pairs)
    for field, observed in (("prim", geometry["f1"]), ("sem", semantic["macro_f1"])):
        if abs(expected[field] - observed * 100) > 0.00501:
            raise ValueError(f"Different {field} score on {folder.name}")
    # Evaluate just the matched subset of reference geometry against the entire
    # reference, with identity matches. This makes the *only* remaining semantic
    # misses the reference intervals outside the actual one-to-one assignment.
    # This idealizes both partial overlaps and labels. It is not an achievable
    # score or the gain that a classifier could realize.
    matched = sorted(j for i, j, q in pairs)
    ideal = cfg.semantic_coverage_metrics(
        ref,
        ref,
        [gg[j] for j in matched],
        gg,
        [(i, j, 1.0) for i, j in enumerate(matched)],
    )
    detail = {}
    for code, row in semantic["per_class"].items():
        missed = ideal["per_class"].get(code, {}).get("fn", 0)
        if missed > row["fn"] + 1e-6:
            raise ValueError("Unmatched mass exceeds total misses")
        detail[by_id[code]] = {
            "f1": round(row["f1"] * 100, 3),
            "fn_total": round(row["fn"], 6),
            "fn_unmatched": round(missed, 6),
            "fn_matched": round(row["fn"] - missed, 6),
            "fp_total": round(row["fp"], 6),
        }
    unpaired = {j for j in range(len(gg))} - set(matched)
    return {
        "sha256": digest(prediction),
        "primitives": round(geometry["f1"] * 100, 4),
        "matched": len(pairs),
        "extra": len(pg) - len(pairs),
        "unmatched": dict(Counter(gg[j].type for j in unpaired)),
        "semantic": round(semantic["macro_f1"] * 100, 4),
        "matched_reference_f1": round(ideal["macro_f1"] * 100, 4),
        "classes": detail,
    }


def summarize(tasks):
    details = [v for row in tasks.values() for v in row["classes"].values()]
    total = sum(d["fn_total"] for d in details)
    lost = sum(d["fn_unmatched"] for d in details)
    if total <= 0:
        raise ValueError("Expected semantic misses")
    return {
        "semantic": round(statistics.mean(r["semantic"] for r in tasks.values()), 3),
        "matched_reference_f1": round(
            statistics.mean(r["matched_reference_f1"] for r in tasks.values()), 3
        ),
        "matched": sum(r["matched"] for r in tasks.values()),
        "extra": sum(r["extra"] for r in tasks.values()),
        "unmatched": dict(
            sum((Counter(r["unmatched"]) for r in tasks.values()), Counter())
        ),
        "fn_total": round(total, 3),
        "fn_unmatched": round(lost, 3),
        "fn_unmatched_pct": round(100 * lost / total, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svgs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=bench_v4.RESULTS_ROOT / "agent_v1")
    args = parser.parse_args()
    if args.out.exists() or not bench_v4.run_integrity_and_leakage_audit()["pass"]:
        parser.error("Expected fresh destination and original dataset")
    results = json.loads((args.run / "results.json").read_text())["results"]
    os.environ.setdefault("SVG_TEXT_BROWSER", bench_v4.CHROME_BIN)
    sys.path.insert(
        0, str(bench_v4.DATASET / bench_v4.ALL_TASKS[0] / "selftest/scorer")
    )
    tasks = {}
    for tid in bench_v4.ALL_TASKS:
        pred = args.svgs / (tid + ".svg")
        row = count_gaps(bench_v4.DATASET / tid, pred, results["offline"][tid])
        tasks[tid] = row
        print(tid, row["matched"], row["unmatched"], flush=True)
    summary = summarize(tasks)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as stream:
        json.dump({"summary": summary, "tasks": tasks}, stream, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
