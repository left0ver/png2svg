"""Score stored alternatives locally. Only --repeat-selection calls the configured API."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from bench_v4 import KIT_DIR, score_svg_official

sys.path.insert(0, str(KIT_DIR))
from cad_blocks import apply
from cad_review import digest, replay, restore
from svg_compiler_v4 import emit_svg_v4


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def variants(state, oracle):
    yield "before", state["before"]
    yield "default", replay(state, state["offline"])[0]
    props = restore(state)
    active = {i for name in state["offline"] for i in state["groups"][name]}
    # Match the representative displayed in the comparison sheet.
    for name, choice in state["decisions"].items():
        index = max(
            state["groups"][name],
            key=lambda i: len(props[i].add) + len(props[i].labels),
        )
        if choice == "B":
            active.add(index)
        else:
            active.discard(index)
    one = [p.copy() for p in state["before"]]
    apply(one, [p for i, p in enumerate(props) if i in active])
    yield "one", one
    yield "model", replay(state, state["selected"])[0]
    if oracle:
        names = [r["kind"] for r in state["rows"]]
        if len(names) > 6:
            raise ValueError("Too many families for exhaustive scoring")
        fixed = set(state["offline"]) - set(names)
        for bits in itertools.product(("A", "B"), repeat=len(names)):
            chosen = fixed | {
                name for name, bit in zip(names, bits, strict=True) if bit == "B"
            }
            yield "".join(bits), replay(state, chosen)[0]


def evaluate(run, tid, oracle, workers):
    work = run / "work" / tid / "work"
    state = load(work / "block_candidates.json")
    data = load(work / "primitives.json")
    texts = load(work / "ocr_texts.json")["texts"]
    if state["after_hash"] != digest(data["primitives"]) or "enabled" in state:
        raise ValueError(f"{tid} has post-selection edits")
    with TemporaryDirectory() as temp:
        outputs = {}
        by_key = {}
        for key, prims in variants(state, oracle):
            value = digest(prims)
            by_key[key] = value
            if value in outputs:
                continue
            path = Path(temp) / (value + ".svg")
            emit_svg_v4(data["width"], data["height"], prims, texts, path)
            outputs[value] = path
        if (
            outputs[by_key["model"]].read_bytes()
            != (run / "svgs" / (tid + ".svg")).read_bytes()
        ):
            raise ValueError(f"{tid} model replay differs from actual SVG")

        def score(path):
            row = score_svg_official(tid, path)
            if not row.get("strict_valid"):
                raise RuntimeError(row)
            return row["total"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = dict(zip(outputs, pool.map(score, outputs.values()), strict=True))
        scores = {k: results[v] for k, v in by_key.items()}
        families = [r["kind"] for r in state["rows"]]
        best = max(
            (v for k, v in scores.items() if not set(k) - {"A", "B"}), default=None
        )
        return {
            "task": tid,
            "families": families,
            "decisions": state["decisions"],
            "scores": scores,
            "best_reviewed_combination": best,
        }


def repeat_selection(run, tid, n):
    from cad_review import model_review, resolve_choices, votes
    from vlm_reviewer import VLMClient, resolve_vlm_config

    work = run / "work" / tid / "work"
    state = load(work / "block_candidates.json")
    cfg = resolve_vlm_config()
    repeats = []
    if state["rows"]:
        for _ in range(n):
            result, meta = model_review(
                VLMClient(cfg), state["rows"], work / "block_review.png"
            )
            decisions = votes(result, state["rows"])
            selected = resolve_choices(state["groups"], state["offline"], decisions)
            repeats.append(
                {
                    "votes": decisions,
                    "same": selected == state["selected"],
                    "ok": meta["ok"],
                }
            )
    return {"task": tid, "repeats": repeats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="A completed full benchmark directory with work caches"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--repeat-selection",
        type=int,
        default=0,
        metavar="N",
        help="Requery the configured model N times per sheet instead of scoring",
    )
    modes.add_argument(
        "--oracle",
        action="store_true",
        help="Evaluate every reviewed A/B combination for analysis only",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--tasks", help="Comma-separated task IDs with candidate snapshots"
    )
    args = parser.parse_args()
    tasks = (
        args.tasks.split(",")
        if args.tasks
        else sorted(
            p.parent.parent.name
            for p in (args.run / "work").glob("*/work/block_candidates.json")
        )
    )
    if not tasks:
        parser.error("No stored candidate snapshots")
    for tid in tasks:
        row = (
            repeat_selection(args.run, tid, args.repeat_selection)
            if args.repeat_selection
            else evaluate(args.run, tid, args.oracle, args.workers)
        )
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
