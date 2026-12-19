"""Does recognizing orphan strokes add information after object fitting?

Only send contact sheets from verified public drawings. Baselines always use
the same frozen detector, fitted parts, and eligible residual groups.
All scoring, including the comparison to the earlier experiment, is post-hoc.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import bench_v4
from bench_agent_lift import check_replay, evaluate, read_sheet
from run_local_drawings import sha, verify_public, verify_source

sys.path.insert(0, str(bench_v4.KIT_DIR))
from agent_lift import assemblies, confirmed
from agent_ownership import classify, residuals, transfer
from agent_planner import Planner, ReplayMismatch, deepseek_client
from cad_blocks import apply
from svg_compiler_v4 import emit_svg_v4

ARMS = ("baseline", "suppress", "walls", "rules", "model")


def run_one(
    image, source, folder, client, previous=None, full=None, *, relations=False
):
    gray, _, found = read_sheet(image, source)
    tid = image.parent.parent.name
    primary = full / "work" / tid / "work" if full else source / "primary"
    before = full / "svgs" / (tid + ".svg") if full else source / "baseline.svg"
    prims = json.loads((primary / "primitives.json").read_text())["primitives"]
    texts = json.loads((primary / "ocr_texts.json").read_text())["texts"]
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "full_" if full else ""
    baseline = folder / (prefix + "baseline.svg")

    def emit(items, path):
        emit_svg_v4(gray.shape[1], gray.shape[0], items, texts, path)

    emit(prims, baseline)
    if sha(baseline) != sha(before):
        raise ValueError("Frozen control does not reproduce")
    lift = confirmed(prims, assemblies(gray, prims, found))
    groups = residuals(gray.shape, prims, lift)
    planner = Planner(client, 6, previous["calls"] if previous is not None else None)
    roles = classify(gray, prims, groups, planner, folder, relations=relations)
    trace = {
        "model": previous["model"] if previous else client.config.model,
        "calls": planner.calls,
        "source_sha256": sha(image),
        "prepared": sha(source / "manifest.json"),
        "sizes": [len(g.ids) for g in groups],
        "choices": roles,
        "fallback": planner.failed,
    }
    if previous is not None and previous != trace:
        raise ReplayMismatch("Different observations or calls for " + tid)
    if apply(prims, lift).get("conflicts"):
        raise ValueError("Unexpected lift conflict")
    emit(prims, baseline)
    rows = {}
    for mode in ARMS:
        props = transfer(prims, groups, roles, mode) if mode != "baseline" else []
        svg = folder / (prefix + mode + ".svg")
        if props:
            items = [p.copy() for p in prims]
            if apply(items, props).get("conflicts"):
                raise ValueError("Overlapping ownership changes")
            emit(items, svg)
        elif svg != baseline:
            shutil.copyfile(baseline, svg)
        rows[prefix + mode] = {
            "sha256": sha(svg),
            "updates": dict(Counter(v for p in props for v in p.labels.values())),
        }
    return rows, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--full", type=Path, help="Also replay identical calls on the frozen Full run"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--relations",
        action="store_true",
        help="Ask for physical relations using the same contact sheets",
    )
    methods = parser.add_mutually_exclusive_group(required=True)
    methods.add_argument(
        "--deepseek",
        action="store_true",
        help="Only for original verified public examples",
    )
    methods.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if (args.out / "results.json").exists():
        parser.error("Expected a fresh destination")
    dataset = bench_v4.DATASET
    images = sorted(dataset.glob("*/input/drawing.png"))
    verify_public(dataset, images)
    for image in images:
        verify_source(image, args.prepared / image.parent.parent.name)
    client = deepseek_client() if args.deepseek else None
    traces = args.out / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    rows = {}
    for image in images:
        t = image.parent.parent.name
        target = traces / (t + ".json")
        original = args.replay / "traces" / target.name if args.replay else target
        prior = (
            json.loads(original.read_text())
            if args.replay or original.exists()
            else None
        )
        inputs = image, args.prepared / t, args.out / "work" / t
        row, trace = run_one(*inputs, client, prior, relations=args.relations)
        if target.exists():
            if json.loads(target.read_text()) != trace:
                raise ReplayMismatch("Conflicting saved trace")
        else:
            with target.open("x") as f:
                json.dump(trace, f, indent=2, ensure_ascii=False)
        if args.full:
            # The public Full control can never trigger an extra network call.
            extra, _ = run_one(
                *inputs, None, trace, args.full, relations=args.relations
            )
            row.update(extra)
        rows[t] = row
        print(t, trace["sizes"], trace["choices"], trace["fallback"], flush=True)
    results = evaluate(args.out, rows)
    check_replay(results, args.replay)
    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    print(results["summary"])


if __name__ == "__main__":
    main()
