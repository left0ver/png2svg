"""Assess object reconstruction on the ten verified public examples only.

Generate every plan before loading the existing class labels. Real and synthetic
benchmarks never mix. Replays recheck every input crop and model decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bench_v4
import cv2
from bench_agent import METRICS, score
from run_local_drawings import KIT, sha, verify_public, verify_source

sys.path.insert(0, str(KIT))
from agent_lift import assemblies, confirmed, frames, interpret, parse_plan, pick
from agent_planner import Planner, ReplayMismatch, deepseek_client
from agent_workspace import safe_check
from cad_blocks import apply
from cad_review import replay as replay_cad
from svg_compiler_v4 import emit_svg_v4, verify_svg_v4

POLICIES = ("baseline", "labels", "direct", "joint", "geometry", "confirmed")


def read_sheet(image, source):
    verify_source(image, source)
    gray = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2GRAY)
    raw = json.loads((source / "raw.json").read_text())
    if any(p["semantic"] for p in raw):
        raise ValueError("Expected unclassified geometry")
    texts = json.loads((source / "primary/ocr_texts.json").read_text())["texts"]
    return gray, texts, frames(gray, raw)


def request(image, source, folder, client, replay):
    gray, texts, found = read_sheet(image, source)
    folder.mkdir(parents=True, exist_ok=True)
    planner = Planner(client, 6, replay["calls"] if replay else None)
    choices = interpret(gray, texts, found, planner, folder)
    trace = {
        "model": replay["model"] if replay else client.config.model,
        "source_sha256": sha(image),
        "prepared": sha(source / "manifest.json"),
        "calls": planner.calls,
        "fallback": planner.failed,
        "choices": choices,
    }
    if replay and replay != trace:
        raise ReplayMismatch("Different lift observations or model inputs")
    return trace


def joint_plan(found, trace):
    paired = []
    for call in trace["calls"]:
        count = min(3, len(found) - len(paired))
        paired.extend(parse_plan(call["answer"], count, allow_partial=True))
    paired.extend([None] * (len(found) - len(paired)))
    return paired


def compare(gray, found, trace, primary, base, folder, prefix="", fits=False):
    data = json.loads((primary / "primitives.json").read_text())
    prims = data["primitives"]
    texts = json.loads((primary / "ocr_texts.json").read_text())["texts"]
    mask = cv2.imread(str(primary / "text_mask.png"), 0) > 127
    if (data["height"], data["width"]) != gray.shape or mask.shape != gray.shape:
        raise ValueError("Mismatched canvas")

    def emit(primitives, to):
        emit_svg_v4(gray.shape[1], gray.shape[0], primitives, texts, to)

    def verify(primitives, svg):
        return verify_svg_v4(
            svg, gray, folder, prims=primitives, tmask=mask, render_images=False
        )

    restored = folder / (prefix + "baseline.svg")
    emit(prims, restored)
    if sha(restored) != sha(base):
        raise ValueError("Control differs from original drawing")
    candidates = primary / "block_candidates.json"
    if fits and candidates.is_file():
        state = json.loads(candidates.read_text())
        if (
            state["source_hash"] != hashlib.sha256(gray.tobytes()).hexdigest()
            or state["selected"] != state["offline"]
        ):
            raise ValueError("Unexpected CAD candidates")
        emit(replay_cad(state, state["selected"])[0], restored)
        if sha(restored) != sha(base):
            raise ValueError("CAD choices do not reproduce the control")
        prims, _ = replay_cad(state, set(state["groups"]))
        emit(prims, restored)
    check = verify(prims, restored)
    if not check["strict_valid"]:
        raise ValueError("Invalid baseline")
    all_parts = assemblies(gray, prims, found)
    paired = joint_plan(found, trace)
    rows = {}
    for policy in ("baseline", "joint", "confirmed") if prefix else POLICIES:
        path = folder / (prefix + policy + ".svg")
        plans = paired if policy == "joint" else trace["choices"]
        if policy == "baseline":
            props = []
        elif policy == "confirmed":
            props = confirmed(prims, all_parts)
        else:
            props = pick(all_parts, plans, policy)
        changes = {}
        rollback = False
        after = check
        if props:
            tmp = [dict(q) for q in prims]
            changes = apply(tmp, props)
            emit(tmp, path)
            after = verify(tmp, path)
            rollback = bool(changes.get("conflicts") or not safe_check(after, check))
        if (not props or rollback) and path != restored:
            shutil.copyfile(restored, path)
            after = check
        rows[prefix + policy] = {
            "sha256": sha(path),
            "parts": changes,
            "rollback": rollback,
            "ink": after["rendered_geo_4px"]["f1"],
            "added": sum(len(p.add) for p in props) if not rollback else 0,
            "removed": sum(len(p.remove) for p in props) if not rollback else 0,
        }
    return rows


def reconstruct(image, source, folder, trace, full=None):
    gray, _, found = read_sheet(image, source)
    primary, base = source / "primary", source / "baseline.svg"
    args = gray, found, trace
    rows = compare(*args, primary, base, folder)
    rows.update(compare(*args, primary, base, folder, prefix="fits_", fits=True))
    if full:
        tid = image.parent.parent.name
        primary = full / "work" / tid / "work"
        base = full / "svgs" / (tid + ".svg")
        rows.update(compare(*args, primary, base, folder, prefix="full_"))
    return rows


def evaluate(folder, rows):
    futures = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for tid, data in rows.items():
            for policy, item in data.items():
                key = (tid, item["sha256"])
                path = folder / "work" / tid / (policy + ".svg")
                if sha(path) != key[1]:
                    raise ValueError("Changed output")
                if key not in futures:
                    futures[key] = pool.submit(score, tid, path)
        for tid, data in rows.items():
            for item in data.values():
                item.update(futures[tid, item["sha256"]].result())
    summary = {}
    for key in next(iter(rows.values())):
        arm = [r[key] for r in rows.values()]
        baseline = key.rpartition("_")[0]
        anchor = baseline + "_baseline" if baseline else "baseline"
        summary[key] = {
            **{m: statistics.mean(v[m] for v in arm) for m in METRICS},
            "minimum": min(v["total"] for v in arm),
            "changed": sum(
                v[key]["sha256"] != v[anchor]["sha256"] for v in rows.values()
            ),
            "valid": sum(v["strict_valid"] for v in arm),
            "fp": sum(len(v["fp"]) for v in arm),
        }
    return {"tasks": rows, "summary": summary}


def check_replay(results, archive):
    """Validate each requested arm, even when Full intermediates were omitted."""
    if not archive or not (archive / "results.json").is_file():
        return
    prior = json.loads((archive / "results.json").read_text())
    if results["tasks"].keys() != prior["tasks"].keys():
        raise ReplayMismatch("Different public examples")

    def check(key, current, expected):
        if any(expected.get(k) != v for k, v in current.items()):
            raise ReplayMismatch("Changed scores or outputs for " + key)

    check("summary", results["summary"], prior["summary"])
    for tid, metrics in results["tasks"].items():
        check(tid, metrics, prior["tasks"][tid])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--full", type=Path, help="Also evaluate on a frozen Full run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--deepseek", action="store_true", help="Send only verified public examples"
    )
    group.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if (args.out / "results.json").exists():
        parser.error("Choose a fresh output folder")
    dataset = bench_v4.DATASET
    images = sorted(dataset.glob("*/input/drawing.png"))
    verify_public(dataset, images)
    for p in images:
        verify_source(p, args.prepared / p.parent.parent.name)
    client = deepseek_client() if args.deepseek else None
    archive = args.out / "traces"
    archive.mkdir(parents=True, exist_ok=True)
    requests = {}
    for p in images:
        tid = p.parent.parent.name
        target = archive / (tid + ".json")
        prior = (args.replay / target.relative_to(args.out)) if args.replay else target
        old = json.loads(prior.read_text()) if args.replay or target.exists() else None
        tr = request(p, args.prepared / tid, args.out / "work" / tid, client, old)
        if target.is_file() and json.loads(target.read_text()) != tr:
            raise ReplayMismatch("Conflicting target trace")
        if not target.is_file():
            with target.open("x") as stream:
                json.dump(tr, stream, indent=2, ensure_ascii=False)
        requests[tid] = tr
        print(tid, len(tr["calls"]), tr["choices"], tr["fallback"], flush=True)
    rows = {}
    for img in images:
        tid = img.parent.parent.name
        rows[tid] = reconstruct(
            img, args.prepared / tid, args.out / "work" / tid, requests[tid], args.full
        )
    if args.score:
        results = evaluate(args.out, rows)
        print(results["summary"])
        check_replay(results, args.replay)
        (args.out / "results.json").write_text(json.dumps(results, indent=2))
    else:
        (args.out / "outputs.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
