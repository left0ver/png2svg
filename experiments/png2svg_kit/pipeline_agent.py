"""Progressive A (route), B (region tools), C (closed loop) reconstruction.

Run with .venv-tools/bin/python. Only --live makes external model calls,
and only for the original verified public examples.
--local-port talks only to an OpenAI-compatible server on loopback.
--replay verifies the exact images and prompts from a previous live run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from agent_planner import (
    Planner,
    ReplayMismatch,
    compact,
    deepseek_client,
    drawing_cues,
    loopback_client,
)
from agent_regions import FOCUS
from agent_workspace import Revision, Workspace
from pipeline_v4 import run_pipeline_v4

MODES = ("route", "regions", "agent")

REGIONAL = """You control regional CAD solvers. First image = source, second = current semantic
map. Gray/unclassified or purple/annotation strokes may include missed objects. True dimensions
and text should stay unclassified. The bottom legend is not part of the drawing.
Look for real missed objects or mixed-use areas. Decide where to run specialists. Choose
regions yourself, including areas missed by the detectors. Both views use BLUE cell labels.
Columns A-H from left to right, rows 1-6 top to bottom. Use cells=["A1"] for one cell or
cells=["B2","D4"] for a rectangle spanning B2 through D4. Multiple cells always expand
to their enclosing rectangle, which may not exceed half the image. Use two corner IDs.
Include complete objects and avoid dimension chains. Prefer targeted scans over broad ones.
Each operation is confined to the selected region. Use up to 4 distinct actions.
- {"tool":"rescan","cells":[...],"route":"architectural","focus":["elevator","wall"]}
  reruns a solver on the crop for 1-4 EXISTING classes. Respect rescans_left.
  On purely structural drawings never guess rooms from diagonal hatching. Room tools
  require local room names there. Solvers: architectural for rooms,
  doors, glass, lifts, furnishings, plumbing, walls; structural_foundation, structural_beam_rebar,
  structural_hybrid (surveyed room plans), structural_steel for mixed metal+RC frame.
- {"tool":"extend","cells":[...],"focus":["wall","glass"]} fills missing parallel mates of
  already detected wall/glass/concrete_beam/steel_beam. Good on interrupted walls or facades.
- {"tool":"stairs","cells":[...]} finds stair flights; require visible treads, not dimensions.
- {"tool":"parking","cells":[...]} finds long rows of rectangular parking bays with
  diagonal lines / wheel stops or repeated vehicle symbols. Use only in real garages.
Do not introduce an absent class: a single false positive class is very expensive. Focus on
recovering the poorly covered parts of existing classes unless a missing class is obvious.
Focus vocabulary: """ + ", ".join(sorted(FOCUS))

PLAN = """
Plan a single batch for the most promising regions. If reliably covered, use an empty list.
Return {"actions":[...],"evidence":"short description of visible targets"}.
"""

REVIEW = """
This is a feedback loop. Inspect the current revision, ink coverage and tool results.
Ink_F1 is a geometry sanity check only; it cannot validate semantics. Inspect any supplied
source/RED edits panels, zoom groups and fit alternatives. You own the choice of solver,
where to inspect, whether to retry and which verified revision to publish.
Try a different tool or area if no edits. Never repeat empty actions. When available, evaluate
the fit alternatives, which can change geometry, before speculative rescans. Use tools above or:
- If solver_conflict is present, image 3 shows a complete alternative computed from raw
  input. Check that first. Choose base="alternate" to adopt, or the active ID to reject.
  Use the steel solver on mixed framing, including RC with steel connections. Trust local
  labels of the rooms for floor plans and repeated reinforcement labels for slab plans.
  Pick the base alone before using any of its fits or symbol tools.
- {"tool":"fit","family":"kind"} enables an available_fits family on the ACTIVE version.
  Compare SOURCE | A red original | B blue proposed, including label-only changes. Use kind
  (not row id) only if B is correct. Repeated instances passed individual geometric checks.
- {"tool":"inspect","cells":[...]} zoom in and extract groups of unidentified strokes for
  the next round; choose one useful region, e.g. furniture or shafts.
- {"tool":"label","group":"id","label":"wall","confidence":"high"} only for an exact
  zoom_groups ID from the latest zoom. Label the RED highlighted strokes, not surrounding ones.
  Do not label a mixed group. If uncertain leave unchanged.
- {"tool":"symbols","family":"id","label":"chair","confidence":"high"} can correct
  repeated visual objects, overriding existing detector labels. Each row shows two
  SOURCE | RED TARGET pairs from different locations, and affects the entire family.
  Refer to the exact ID in symbols. If the two samples are clearly the same object
  and mislabeled, choose chair, bed, table, sofa, sink, toilet, urinal, bathtub,
  squat_toilet, other_plumbing_fixture, parking_space, fire_hydrant, drain, or unknown
  for non-targets like plants, lights, decorations. Skip mixed, correct or ambiguous
  rows. New classes or removal of a whole class require unambiguous evidence.
Return {"base":"revision ID","actions":[...],"finish":false,"evidence":"brief observations"}.
Default base is active. To undo bad edits, choose a prior revision as base. Finish when
satisfied with actions=[] and finish=true. After trying an edit, check the result before
finishing. With only one call left, do not request inspection or a new global solver.
"""


def run(image: Path, output: Path, work: Path, mode: str, planner: Planner, model: str):
    if mode not in MODES or output.suffix.lower() != ".svg":
        raise ValueError("Select a valid mode and .svg output")
    if not image.is_file() or output.resolve() == image.resolve():
        raise ValueError("Specify an input image and a separate output")
    if output.resolve().is_relative_to(work.resolve()):
        raise ValueError("Keep final output outside the checkpoint directory")
    if work.exists() and any(work.iterdir()):
        raise ValueError(
            "Choose an empty work directory; old decisions must not leak into a new run"
        )
    work.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    source_hash = hashlib.sha256(image.read_bytes()).hexdigest()
    stages = {}
    inputs = {}

    def select(gray, texts, prims, mask):
        inputs.update(gray=gray, texts=texts, raw=[q.copy() for q in prims], mask=mask)
        return planner.route(gray, texts, work / "source.png")

    a = work / "A.svg"
    folder = work / "primary"
    first = run_pipeline_v4(
        image,
        a,
        work_dir=folder,
        use_vlm=False,
        sem_ver="v4",
        render_verify_images=False,
        route_selector=select,
    )
    if not first.get("ok") or not first["verification"]["strict_valid"]:
        raise ValueError("Invalid initial revision")
    state = json.loads((folder / "primitives.json").read_text())
    initial = Revision(
        state["primitives"], state["geo_meta"], first["verification"], a, folder
    )
    desk = Workspace(work, **inputs, initial=initial)

    def checkpoint(stage):
        rev = desk.versions[desk.current]
        target = work / f"{stage}.svg"
        if target != rev.svg:
            shutil.copyfile(rev.svg, target)
        calls = planner.calls
        stages[stage] = {
            "revision": desk.current,
            "solver": rev.meta["drawing_subtype"],
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "seconds": round(time.monotonic() - t0, 3),
            "decisions": len(calls),
            "requests": len(calls) if planner.replay is None else 0,
            "cost_usd": round(sum(c["cost_usd"] for c in calls), 6)
            if planner.replay is None
            else 0,
            "strict_valid": rev.check["strict_valid"],
            "rendered_geo_4px": rev.check["rendered_geo_4px"],
        }

    checkpoint("A")
    if mode != "route":
        if planner.remaining:
            info, images = desk.observe("plan", False)
            info["ocr"] = drawing_cues(desk.texts)
            decision = planner.ask("regions", REGIONAL + PLAN + compact(info), images)
            desk.execute("B", decision, regional=True)
        checkpoint("B")
    if mode == "agent":
        step = 0
        if planner.remaining:
            desk.compare_routes()
        while planner.remaining:
            step += 1
            tag = f"C{step}"
            info, images = desk.observe(tag, True)
            info["calls_left_including_this"] = planner.remaining
            info["route_observations"] = planner.calls[0]["answer"].get("evidence", "")
            decision = planner.ask("review", REGIONAL + REVIEW + compact(info), images)
            if not decision:
                break
            desk.execute(tag, decision)
            if decision.get("finish") is True or (
                not decision.get("actions") and desk.current == info["active"]
            ):
                break
        checkpoint("C")
    if planner.replay is not None and len(planner.calls) != len(planner.replay):
        raise ReplayMismatch("Unused decisions at end of trace")
    final = desk.versions[desk.current]
    result = {
        "mode": mode,
        "model": model,
        "source_sha256": source_hash,
        "max_calls": planner.limit,
        "live": planner.replay is None,
        "stages": stages,
        "calls": planner.calls,
        "tools": desk.records,
        "initial": initial.describe(),
        "final": final.describe(),
        "automatic_solver": initial.meta.get(
            "automatic_subtype", initial.meta["drawing_subtype"]
        ),
        "verification": final.check,
        "primary_timings": first["timings"],
        "fallback": planner.failed,
        "revision": desk.current,
    }
    (work / "final_primitives.json").write_text(
        compact({"geo_meta": final.meta, "primitives": final.prims})
    )
    if output.resolve() != final.svg.resolve():
        shutil.copyfile(final.svg, output)
    (work / "trace.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=MODES, default="agent")
    ap.add_argument("--max-calls", type=int, default=5)
    ap.add_argument("--local-model", help="Explicit model served on the loopback port")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--live",
        action="store_true",
        help="Send only verified public drawing previews and OCR to DeepSeek",
    )
    source.add_argument(
        "--replay", type=Path, help="Run without a network using a matching trace.json"
    )
    source.add_argument(
        "--local-port", type=int, help="Only contact 127.0.0.1 on this port"
    )
    args = ap.parse_args()
    if (args.local_port is not None) != bool(args.local_model):
        ap.error("--local-port and --local-model must be specified together")
    if args.replay:
        data = json.loads(args.replay.read_text())
        if data["source_sha256"] != hashlib.sha256(args.image.read_bytes()).hexdigest():
            raise ReplayMismatch("Different source image")
        planner = Planner(None, data["max_calls"], data["calls"])
        model = data["model"]
        args.mode = data["mode"]
    elif args.local_port is not None:
        model = args.local_model
        planner = Planner(loopback_client(args.local_port, model), args.max_calls)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from run_local_drawings import verify_public_image

        try:
            verify_public_image(args.image)
        except ValueError as exc:
            ap.error(str(exc))
        client = deepseek_client()
        model = client.config.model
        planner = Planner(client, args.max_calls)
    result = run(args.image, args.output, args.work_dir, args.mode, planner, model)
    if args.replay:
        for stage, current in result["stages"].items():
            if data["stages"][stage]["sha256"] != current["sha256"]:
                raise ReplayMismatch(f"Different SVG for stage {stage}")
    print(compact({k: result[k] for k in ("stages", "fallback", "revision", "model")}))


if __name__ == "__main__":
    main()
