"""Counterfactual with all precomputed CAD fits enabled, no model calls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bench_v4 as v4
from bench_agent import aggregate, controls, digest, score

sys.path.insert(0, str(v4.KIT_DIR))
from cad_review import replay
from svg_compiler_v4 import emit_svg_v4


def generate(run, tid, target):
    root = run / "work" / tid / "work"
    baseline = run / "svgs" / f"{tid}.svg"
    archive = root / "block_candidates.json"
    if not archive.is_file():
        return {}, baseline
    state = json.loads(archive.read_text())
    if state["offline"] != state["selected"]:
        raise ValueError("Expected offline candidates")
    data = json.loads((root / "primitives.json").read_text())
    ocr = json.loads((root / "ocr_texts.json").read_text())["texts"]

    def build(chosen, path):
        prims, _ = replay(state, chosen)
        emit_svg_v4(data["width"], data["height"], prims, ocr, path)

    orig = target / f"{tid}_base.svg"
    build(state["selected"], orig)
    if digest(orig) != digest(baseline):
        raise ValueError(f"Baseline mismatch on {tid}")
    extra = {
        k: len(v) for k, v in state["groups"].items() if k not in state["selected"]
    }
    if not extra:
        return {}, baseline
    result = target / f"{tid}.svg"
    build(set(state["groups"]), result)
    return extra, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not v4.run_integrity_and_leakage_audit()["pass"]:
        parser.error("Integrity audit failed")
    target = args.out / "svgs"
    target.mkdir(exist_ok=True, parents=True)
    baseline = controls(args.offline / "results.json", v4.ALL_TASKS, "offline")
    files = {t: generate(args.offline, t, target) for t in v4.ALL_TASKS}
    rows = {}
    for tid, (added, path) in files.items():
        result = baseline[tid].copy()
        if added:
            result.update(score(tid, path))
        rows[tid] = {
            **result,
            "extra": added,
            "sha256": digest(path),
            "baseline_total": baseline[tid]["total"],
        }
    summary = aggregate(rows)
    # Only scores are recomputed. Reused control timings would be misleading.
    summary.pop("seconds")
    for row in rows.values():
        row.pop("seconds")
    data = {"summary": summary, "results": rows}
    (args.out / "results.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )
    print(summary)


if __name__ == "__main__":
    main()
