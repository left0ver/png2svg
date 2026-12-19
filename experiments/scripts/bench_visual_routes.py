"""Controlled OCR outage at the routing boundary, with original input pixels intact.

Run using .venv-tools. Both arms use the same OCR for vectorization, labeling
and text output. No coordinates or reference data enter route selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import bench_v4 as v4
import cv2
from bench_agent import score

sys.path.insert(0, str(v4.KIT_DIR))
from agent_planner import Planner, deepseek_client
from cad_review import reconstruct
from pipeline_v4 import _run_stage2_vectorize, _run_stage3_semantics
from revec_local import refine_fixture_rois_3x
from semantic_v4 import (
    _detect_axis_bubbles_and_grid,
    _find_door_pairs,
    classify_drawing_type,
    include_detached_wings,
)
from svg_compiler_v4 import emit_svg_v4
from vector_features import estimate_dominant_axes


def geometry_route(prims, gray):
    height, width = gray.shape
    angle = estimate_dominant_axes(prims)[0]
    bubbles, grid, _, _, env = _detect_axis_bubbles_and_grid(
        prims, width, height, angle, gray=gray
    )
    x, y, u, v = env = include_detached_wings(prims, env, width, height)
    excluded = set(bubbles) | set(grid)
    for p in prims:
        left, top, right, bottom = p["bbox"]
        if right < x or bottom < y or left > u or top > v:
            excluded.add(p["id"])
    doors = _find_door_pairs(prims, excluded)[2]
    return classify_drawing_type(prims, [], len(doors), angle, env)[1]


def render_route(raw, gray, mask, texts, solver, folder):
    folder.mkdir(exist_ok=True, parents=True)
    prims = [p.copy() for p in raw]
    _, meta, _, _ = _run_stage3_semantics(
        prims,
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        texts,
        mask,
        sem_ver="v4",
        drawing_type=solver,
    )
    refine_fixture_rois_3x(gray, mask, prims)
    reconstruct(gray, prims, meta, texts, folder, tmask=mask)
    svg = folder / "result.svg"
    emit_svg_v4(gray.shape[1], gray.shape[0], prims, texts, svg)
    return svg, meta["drawing_subtype"]


def generate(tid, args, client):
    src = v4.DATASET / tid / "input/drawing.png"
    folder = args.out / "work" / tid
    folder.mkdir(parents=True, exist_ok=True)
    gray = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2GRAY)
    replay = None
    if args.replay:
        replay = json.loads((args.replay / "traces" / f"{tid}.json").read_text())
    planner = Planner(client, 1, replay["calls"] if replay else None)
    visual = planner.route(gray, [], folder / "source.png")
    baseline = args.offline / "work" / tid / "work"
    mask = cv2.imread(str(baseline / "text_mask.png"), 0) > 127
    texts = json.loads((baseline / "ocr_texts.json").read_text())["texts"]
    raw, _, _ = _run_stage2_vectorize(gray, mask, "v4")
    geom = geometry_route(raw, gray)
    choices = {
        "control": "auto",
        "no_ocr": geom,
        "image": geom if visual == "auto" else visual,
    }
    paths = {}
    rendered = {}
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    for arm, solver in choices.items():
        if solver not in rendered:
            path, actual = render_route(raw, gray, mask, texts, solver, folder / arm)
            rendered[actual] = path
            choices[arm] = actual
        paths[arm] = rendered[choices[arm]]
    if (args.offline / "svgs" / f"{tid}.svg").read_bytes() != paths[
        "control"
    ].read_bytes():
        raise RuntimeError(
            f"Different control bytes for {tid}. Rebuild baseline first."
        )
    info = {
        "source_sha256": digest,
        "model": replay["model"] if replay else client.config.model,
        "calls": planner.calls,
        "routes": choices,
        "hashes": {
            k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()
        },
    }
    if replay and replay != info:
        raise RuntimeError(f"Replay mismatch for {tid}")
    (args.out / "traces" / f"{tid}.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2)
    )
    print(tid, choices, flush=True)
    return info, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        type=Path,
        required=True,
        help="Offline run dir with unmodified work and svgs",
    )
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", action="store_true")
    group.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if not v4.run_integrity_and_leakage_audit()["pass"]:
        parser.error("Dataset integrity or code audit failed")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    (args.out / "traces").mkdir(parents=True, exist_ok=True)
    client = deepseek_client() if args.live else None
    prepared = {tid: generate(tid, args, client) for tid in v4.ALL_TASKS}
    rows = {}
    for tid, (trace, paths) in prepared.items():
        scored = {p: score(tid, p) for p in dict.fromkeys(paths.values())}
        rows[tid] = {
            "routes": trace["routes"],
            "scores": {arm: scored[p] for arm, p in paths.items()},
        }
    summary = {
        arm: mean(row["scores"][arm]["total"] for row in rows.values())
        for arm in ("control", "no_ocr", "image")
    }
    data = {
        "means": summary,
        "tasks": rows,
        "fallbacks": [
            tid for tid, (r, _) in prepared.items() if not r["calls"][0]["ok"]
        ],
    }
    (args.out / "results.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2)
    )
    print(summary)


if __name__ == "__main__":
    main()
