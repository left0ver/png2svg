"""Two independent blind classifications of recurring CAD elements.

The model selects an object name from the competition vocabulary directly.
Do not use proposals or the initial semantic map to generate the examples.
For a no-model control, propagate the majority of existing labels across the
same instances. Both outputs have exactly the baseline geometry and text.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from run_local_drawings import KIT, sha, verify_public, verify_source

sys.path.insert(0, str(KIT))
from agent_focus import _tile
from agent_planner import (
    Planner,
    ReplayMismatch,
    compact,
    deepseek_client,
    drawing_cues,
)
from agent_symbols import EDITABLE, OBJECTS, find_families
from svg_compiler_v4 import (
    TARGET_SEMANTICS,
    draw_prim,
    emit_svg_v4,
    render_original_with_grid,
)

EXTRA = {"elevator", "stairs"}

PROMPT = """请给 CAD 图中重复出现的图形直接命名。第一张为完整原图，第二张的每一行是一项独立任务。
左图是上下文，右图红色的是要识别的线。不按房间里通常有什么来猜，也不照搬相邻物品的名称。
以红色线组成的物件为准。多种物件连在一起用 mixed，非目标符号用 other，不能判定用 unsure。
例如仅有文字、轴号、灯具、绿植和装饰符号都用 other。可以用的类别如下。
洗手盆 sink，小便器 urinal，坐便器 toilet，浴缸 bathtub，蹲便器 squat_toilet，
其他洁具 other_plumbing_fixture，排水管道或地漏 drain，消火栓 fire_hydrant。
桌 table，椅 chair，床 bed，沙发 sofa，停车位或汽车平面符号 parking_space。
电梯 elevator，楼梯 stairs，单开门 single_leaf_door，双开门 double_leaf_door，
洞口 opening，窗玻璃 glass，墙 wall，轴网 grid，混凝土柱 concrete_column，钢柱 steel_column，
混凝土梁 concrete_beam，钢梁 steel_beam，结构基础 foundation，桩 pile，钢筋 rebar。
"""
FORMAT = """只返回一个 JSON 对象，objects 是每行一个对象的数组。每个对象必须有四个字段，
id 用所示行号（如 R1），class 用上述英文名称，confidence 用 high 或 low，
detail 简述该物体的可见特征。行号和来自原图的 OCR 文字如下。
"""

ROLE_FORMAT = """先区分“红线本身表示什么”和“红线旁边的构件是什么”。以红色笔画的功能为准。
尺寸线及其斜短划、界线、引出线、符号编号即使注明了某个物体的尺寸，也不属于被说明的物体。
若忽略所有灰色线，红色本身是否仍是该构件的组成部分？指出直接可见的判断依据。
只返回一个 JSON 对象，objects 为数组，每行一个对象。每项按以下次序填写，
id 为所示行号，detail 简短描述红线与邻近物体的关系，
role 为 component 构件及其构造线、dimension 尺寸、note 其他标注、mixed 混合、unknown 不清楚，
class 为构件英文名，非构件填 other，confidence 为 high 或 low。行号及图内 OCR 文字如下。
"""


def sheet(gray, raw, batch, path, second):
    """Use a distant instance in a different row for the independent view."""
    order = list(range(len(batch)))
    if second:
        order = order[1:] + order[:1]
    tags = {}
    rows = []
    for i, index in enumerate(order):
        group = batch[index]
        origin = group[0]
        obj = (
            max(group[1:], key=lambda p: math.dist(p.center, origin.center))
            if second
            else origin
        )
        targets = [raw[j] for j in obj.ids]
        tiles = [
            _tile(gray, obj.box, 340, 3.6),
            _tile(gray, obj.box, 340, 1.42, targets),
        ]
        row = cv2.copyMakeBorder(
            np.hstack(tiles), 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(244, 244, 244)
        )
        tag = f"R{i + 1}"
        cv2.putText(
            row,
            tag + "   Context                                 Target",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        tags[tag] = index
        rows.append(row)
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError("Could not save object view")
    return tags


def read_votes(reply, tags, *, stroke_role=False):
    rows = reply.get("objects")
    if not isinstance(rows, list) or len(rows) != len(tags):
        return {}
    seen = set()
    votes = {}
    for row in rows:
        if not isinstance(row, dict):
            return {}
        tag = row.get("id")
        label = row.get("class")
        if (
            not isinstance(tag, str)
            or tag not in tags
            or tag in seen
            or not isinstance(label, str)
        ):
            return {}
        seen.add(tag)
        if stroke_role and row.get("role") != "component":
            continue
        if label in TARGET_SEMANTICS and row.get("confidence") == "high":
            votes[tags[tag]] = label
    return votes


def classify(gray, raw, texts, work, planner, *, stroke_role=False):
    # No detector state or default predictions are accessible at this point.
    if any(p.get("semantic") for p in raw):
        raise ValueError("Expected raw, unlabeled components")
    families = find_families(raw, gray.shape)[:12]
    if not families:
        return [], []
    source = work / "source.png"
    render_original_with_grid(gray, source, 1150, 820)
    votes = []
    for start in range(0, len(families), 4):
        batch = families[start : start + 4]
        both = []
        for side in range(2):
            path = work / f"view_{start}_{side}.png"
            tags = sheet(gray, raw, batch, path, side)
            context = {
                "required_ids": list(tags),
                "words": drawing_cues(texts)["words"],
            }
            prompt = PROMPT + (ROLE_FORMAT if stroke_role else FORMAT)
            reply = planner.ask("identify", prompt + compact(context), [source, path])
            both.append(read_votes(reply, tags, stroke_role=stroke_role))
        votes.extend([(both[0].get(i), both[1].get(i)) for i in range(len(batch))])
    return families, votes


def remap(raw, prims, obj):
    """Match a raw object to rebuilt strokes using two-way coverage.

    The reconstruction may have retired, split or joined original strokes.
    Ignore primitive numbering and reject partial objects and crossing lines.
    """
    x, y, r, b = obj.box
    matte = np.zeros((b - y + 4, r - x + 4), np.uint8)
    for i in obj.ids:
        draw_prim(matte, raw[i], x - 2, y - 2, 1, (255, 255, 255), 1)
    mask = matte > 80
    if not mask.any():
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    support = cv2.dilate(mask.astype(np.uint8), kernel)
    matched = np.zeros_like(matte)
    stroke = np.zeros_like(matte)
    found = []
    for i, p in enumerate(prims):
        if p.get("deleted") or p["semantic"] not in EDITABLE | EXTRA:
            continue
        u, v, w, h = p["bbox"]
        if u < x - 1 or v < y - 1 or w > r + 1 or h > b + 1:
            continue
        stroke.fill(0)
        draw_prim(stroke, p, x - 2, y - 2, 1, (255, 255, 255), 1)
        drawn = stroke > 80
        if drawn.any() and support[drawn].mean() >= 0.95:
            matched[drawn] = 1
            found.append(i)
    if cv2.dilate(matched, kernel)[mask].mean() < 0.85:
        return []
    return found


def assignments(raw, prims, group, pair, *, expand=False):
    matches = [remap(raw, prims, obj) for obj in group]
    ids = sorted({i for items in matches for i in items})
    labels = Counter(prims[i]["semantic"] for i in ids)
    common = labels.most_common(1)
    consensus = common[0][0] if common and common[0][1] > len(ids) / 2 else None
    agree = pair[0] if pair[0] == pair[1] else None

    def edits(label, allowed=OBJECTS | EXTRA):
        if label not in allowed:
            return {}
        return {i: label for i in ids if prims[i]["semantic"] != label}

    changes = {"model": edits(agree), "majority": edits(consensus)}
    if expand:
        # Only relax the destination class filter. Keep the exact same paired
        # votes, object groups, source protections and geometric matching.
        changes["expanded"] = edits(agree, TARGET_SEMANTICS)
    evidence = {
        "instances": len(group),
        "mapped": sum(bool(m) for m in matches),
        "votes": list(pair),
        "eligible": len(ids),
        "prior": dict(labels),
        "changed": {k: len(d) for k, d in changes.items()},
    }
    return changes, evidence


def solve(image, prepared, work, planner, *, expand=False, stroke_role=False):
    verify_source(image, prepared)
    work.mkdir(parents=True, exist_ok=False)
    gray = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2GRAY)
    raw = json.loads((prepared / "raw.json").read_text())
    texts = json.loads((prepared / "primary/ocr_texts.json").read_text())["texts"]
    families, votes = classify(gray, raw, texts, work, planner, stroke_role=stroke_role)
    if planner.replay is not None and planner.calls != planner.replay:
        raise ReplayMismatch("Unused classifications")
    prims = json.loads((prepared / "primary/primitives.json").read_text())["primitives"]
    reports = []
    updates = {"model": {}, "majority": {}}
    if expand:
        updates["expanded"] = {}
    for group, pair in zip(families, votes, strict=True):
        changes, record = assignments(raw, prims, group, pair, expand=expand)
        reports.append(record)
        for arm, pending in changes.items():
            if updates[arm].keys() & pending.keys():
                raise ValueError("Overlapping repeated objects")
            updates[arm].update(pending)
    hashes = {}
    for arm, edits in {"baseline": {}, **updates}.items():
        copy = [dict(q, semantic=edits.get(q["id"], q["semantic"])) for q in prims]
        output = work / (arm + ".svg")
        emit_svg_v4(gray.shape[1], gray.shape[0], copy, texts, output)
        hashes[arm] = sha(output)
    if hashes["baseline"] != sha(prepared / "baseline.svg"):
        raise ValueError("Control differs from original SVG")
    return {
        "source_sha256": sha(image),
        "calls": planner.calls,
        "fallback": planner.failed,
        "families": reports,
        "hashes": hashes,
        "edits": {k: len(v) for k, v in updates.items()},
    }


def original_arms(trace):
    """Verify the original arms when appending an offline vocabulary ablation."""

    def old(values):
        return {key: value for key, value in values.items() if key != "expanded"}

    return dict(
        trace,
        hashes=old(trace["hashes"]),
        edits=old(trace["edits"]),
        families=[dict(r, changed=old(r["changed"])) for r in trace["families"]],
    )


def score_public(out, rows):
    """Compute official metrics only after every prediction has been frozen."""
    from bench_agent import score

    values = {}
    for tid, row in rows.items():
        scores = {}
        values[tid] = {}
        for name, digest in row["hashes"].items():
            svg = out / "work" / tid / (name + ".svg")
            if sha(svg) != digest:
                raise ValueError("Changed prediction")
            if digest not in scores:
                scores[digest] = score(tid, svg)
            values[tid][name] = scores[digest]
    summary = {}
    for name in next(iter(rows.values()))["hashes"]:
        arm = [r[name] for r in values.values()]
        summary[name] = {
            "total": statistics.mean(s["total"] for s in arm),
            "sem": statistics.mean(s["sem"] for s in arm),
            "valid": sum(s["strict_valid"] for s in arm),
            "false_classes": sum(len(s["fp"]) for s in arm),
        }
    data = {"summary": summary, "tasks": values}
    (out / "scores.json").write_text(json.dumps(data, indent=2))
    print(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument(
        "--deepseek",
        action="store_true",
        help="Send verified public previews and OCR to DeepSeek",
    )
    mode.add_argument(
        "--live-public",
        type=Path,
        metavar="LOCAL_PUBLIC_RUN",
        help="Send only verified public previews matching a prior local run to the configured VLM",
    )
    ap.add_argument("--score-public", action="store_true")
    ap.add_argument(
        "--stroke-role",
        action="store_true",
        help="Ask what the highlighted strokes themselves do before assigning a class",
    )
    ap.add_argument(
        "--expand",
        action="store_true",
        help="Also allow any valid destination class in an offline paired replay",
    )
    args = ap.parse_args()
    if args.expand and not args.replay:
        ap.error("--expand must reuse recorded calls via --replay")
    images = sorted(args.dataset.glob("*/input/drawing.png"))
    if not images or (args.out.exists() and any(args.out.iterdir())):
        ap.error("Expected a dataset and fresh output directory")
    if args.score_public or args.live_public or args.deepseek:
        try:
            verify_public(args.dataset, images)
        except ValueError as exc:
            ap.error(str(exc))
    if args.live_public:
        from tempfile import TemporaryDirectory

        # Verify all input and per-request image/prompt hashes locally before
        # opening the first connection. This also checks the control SVGs.
        with TemporaryDirectory() as temp:
            for image in images:
                tid = image.parent.parent.name
                previous = json.loads(
                    (args.live_public / "traces" / (tid + ".json")).read_text()
                )
                if previous["fallback"]:
                    ap.error("Incomplete paired control")
                replay = Planner(None, 6, previous["calls"])
                result = solve(
                    image,
                    args.prepared / tid,
                    Path(temp) / tid,
                    replay,
                    stroke_role=args.stroke_role,
                )
                if dict(result, model=previous["model"]) != previous:
                    raise ReplayMismatch("Paired public inputs changed for " + tid)
    if args.deepseek:
        for image in images:
            verify_source(image, args.prepared / image.parent.parent.name)
    client = deepseek_client() if args.live_public or args.deepseek else None
    logs = args.out / "traces"
    logs.mkdir(parents=True)
    rows = {}
    for image in images:
        tid = image.parent.parent.name
        old = (
            json.loads((args.replay / "traces" / (tid + ".json")).read_text())
            if args.replay
            else None
        )
        planner = Planner(client, 6, old["calls"] if old else None)
        tr = solve(
            image,
            args.prepared / tid,
            args.out / "work" / tid,
            planner,
            expand=args.expand,
            stroke_role=args.stroke_role,
        )
        tr["model"] = old["model"] if old else client.config.model
        compare = (
            original_arms(tr) if args.expand and "expanded" not in old["hashes"] else tr
        )
        if old and compare != old:
            raise ReplayMismatch("Changed output or decisions for " + tid)
        (logs / (tid + ".json")).write_text(
            json.dumps(tr, ensure_ascii=False, indent=2)
        )
        rows[tid] = {k: tr[k] for k in ("edits", "hashes", "fallback")}
        rows[tid].update(calls=len(tr["calls"]), families=len(tr["families"]))
        print(
            tid,
            len(tr["families"]),
            len(tr["calls"]),
            tr["edits"],
            tr["fallback"],
            flush=True,
        )
    (args.out / "results.json").write_text(json.dumps(rows, indent=2))
    if args.score_public:
        score_public(args.out, rows)


if __name__ == "__main__":
    main()
