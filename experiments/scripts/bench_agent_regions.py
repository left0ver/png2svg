"""Isolate the value of the model's chosen regions on the public benchmark.

Keep the action order, tool, solver, target labels and bounding rectangle size.
Only relocate the rectangle. The two alternative policies use no model calls,
but their other decisions still originate from the same recorded model plan.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
from pathlib import Path

import bench_v4 as bench
import cv2
import numpy as np
from bench_agent import digest, score

sys.path.insert(0, str(bench.KIT_DIR))
from agent_regions import cell_box
from agent_workspace import Revision, Workspace
from svg_compiler_v4 import emit_svg_v4

POLICIES = ("model", "opposite", "density")


def gap_map(prims, shape):
    height, width = shape[:2]
    counts = np.zeros((6, 8), np.int32)
    for p in prims:
        if p.get("deleted") or p["semantic"] or p["type"] == "circle":
            continue
        left, top, right, bottom = p["bbox"]
        col = int((left + right) * 4 / width)
        row = int((top + bottom) * 3 / height)
        if 0 <= row < 6 and 0 <= col < 8:
            counts[row, col] += 1
    return counts


def relocate(plan, policy, counts):
    if policy not in POLICIES:
        raise ValueError("Unknown region policy")
    if policy == "model":
        return plan
    fresh = counts.copy()
    actions = []
    for item in plan["actions"]:
        cells = item["cells"]
        cell_box(cells, (600, 800))
        xs = [ord(v[0]) - ord("A") for v in cells]
        ys = [int(v[1]) - 1 for v in cells]
        width = max(xs) - min(xs) + 1
        height = max(ys) - min(ys) + 1
        if policy == "opposite":
            x, y = 7 - max(xs), 5 - max(ys)
        else:
            # Prefer the greatest number of unclassified, as yet unvisited
            # strokes. Stable upper-left ordering breaks ties.
            windows = np.lib.stride_tricks.sliding_window_view(fresh, (height, width))
            totals = windows.sum((-1, -2))
            y, x = map(int, np.unravel_index(totals.argmax(), totals.shape))
            fresh[y : y + height, x : x + width] = 0
        a = f"{chr(ord('A') + x)}{y + 1}"
        b = f"{chr(ord('A') + x + width - 1)}{y + height}"
        actions.append(dict(item, cells=[a] if a == b else [a, b]))
    return dict(plan, actions=actions)


def generate(tid, base, dest):
    root = base / "work" / tid
    primary = root / "primary"
    trace = json.loads((base / "traces" / (tid + ".json")).read_text())
    image = bench.DATASET / tid / "input/drawing.png"
    if (
        digest(image) != trace["source_sha256"]
        or digest(root / "A.svg") != trace["stages"]["A"]["sha256"]
    ):
        raise ValueError("Different source or starting revision")
    if len(trace["calls"]) < 2 or trace["calls"][1]["step"] != "regions":
        raise ValueError("Expected a recorded B plan")
    plan = trace["calls"][1]["answer"]
    if any(a["tool"] not in {"rescan", "stairs", "extend"} for a in plan["actions"]):
        raise ValueError(
            "This control supports region actions without raw-object scans"
        )
    gray = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2GRAY)
    mask = cv2.imread(str(primary / "text_mask.png"), 0) > 127
    texts = json.loads((primary / "ocr_texts.json").read_text())["texts"]
    data = json.loads((primary / "primitives.json").read_text())
    prims = data["primitives"]
    check = json.loads((primary / "pipeline_v4_summary.json").read_text())[
        "verification"
    ]
    dest.mkdir(parents=True)
    emit_svg_v4(gray.shape[1], gray.shape[0], prims, texts, dest / "A.svg")
    source = digest(dest / "A.svg")
    if source != trace["stages"]["A"]["sha256"]:
        raise ValueError("Mismatched materialized A")
    counts = gap_map(prims, gray.shape)
    states = {"A": {"sha256": source}}
    for name in POLICIES:
        folder = dest / name
        folder.mkdir()
        initial = Revision(prims, data["geo_meta"], check, dest / "A.svg", primary)
        ws = Workspace(folder, gray, texts, [], mask, initial)
        choice = relocate(plan, name, counts)
        ws.execute("B", choice, regional=True)
        out = dest / (name + ".svg")
        shutil.copyfile(ws.versions[ws.current].svg, out)
        states[name] = {
            "sha256": digest(out),
            "actions": choice["actions"],
            "results": ws.records,
        }
    states["same_as_recorded"] = (
        states["model"]["sha256"] == trace["stages"]["B"]["sha256"]
    )
    return states


def evaluate(base, out, records):
    original = json.loads((base / "results.json").read_text())["results"]
    keys = ("total", "sem", "strict_valid", "fp")
    arms = ("A", *POLICIES)
    for tid, data in records.items():
        known = {}
        for stage in "AB":
            row = original[stage][tid]
            if digest(base / "work" / tid / (stage + ".svg")) != row["sha256"]:
                raise ValueError("Stale score for " + tid)
            known[row["sha256"]] = row
        for name in arms:
            item = data[name]
            key = item["sha256"]
            path = out / "work" / tid / (name + ".svg")
            if digest(path) != key:
                raise ValueError("Changed ablation output")
            if key not in known:
                known[key] = score(tid, path)
            item.update({k: known[key][k] for k in keys})
    summary = {}
    for name in arms:
        rows = [r[name] for r in records.values()]
        summary[name] = {
            "total": statistics.mean(r["total"] for r in rows),
            "sem": statistics.mean(r["sem"] for r in rows),
            "valid": sum(r["strict_valid"] for r in rows),
            "fp": sum(len(r["fp"]) for r in rows),
        }
    return {
        "summary": summary,
        "identical_B": sum(r["same_as_recorded"] for r in records.values()),
        "tasks": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        help="Complete bench_agent run including work files",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cpu", action="store_true", help="Run all three policies with CPU inference"
    )
    args = parser.parse_args()
    if not bench.run_integrity_and_leakage_audit()["pass"]:
        parser.error("Audit failed")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a new output directory")
    if args.cpu:
        import onnxruntime as ort
        import semantic_v4

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        for k, p in (("seg", semantic_v4.SEG_ONNX), ("det", semantic_v4.DET_ONNX)):
            semantic_v4._ORT_CACHE[k] = ort.InferenceSession(
                str(p), options, providers=["CPUExecutionProvider"]
            )
    records = {}
    for tid in bench.ALL_TASKS:
        records[tid] = generate(tid, args.base, args.out / "work" / tid)
        print(tid, "matched", records[tid]["same_as_recorded"], flush=True)
    report = evaluate(args.base, args.out, records)
    report["cpu"] = args.cpu
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print(report["summary"])


if __name__ == "__main__":
    main()
