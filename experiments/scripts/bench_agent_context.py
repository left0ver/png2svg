"""Counterfactual checks for the focused policy, independent of the competition data.

Each pair uses identical geometry and detector priors. The synthetic sheet's
title changes the intended use. These are decisions, not leaderboard scores.
Use --deepseek for synthetic inputs, or --replay for no network.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "png2svg_kit"))
from agent_assemblies import cross_marks, parking, round_seating
from agent_focus import execute
from agent_planner import Planner, ReplayMismatch, deepseek_client
from cad_blocks import chain, circle, line
from svg_compiler_v4 import (
    _get_pil_font,
    _prim_bbox,
    draw_prim,
    emit_svg_v4,
    verify_svg_v4,
)

TITLES = {
    "parking": ("地下二层汽车库平面图", "员工更衣室储物柜平面布置"),
    "seating": ("宴会厅餐桌椅平面布置", "机房圆形风机与叶片详图"),
    "cross_marks": ("大厅照明灯具定位图", "卫生间地漏排水平面图"),
}
ANGLES = (0, 90, 15)
TRANSFER_TITLES = {
    "parking": ("小客车泊位编号及行车路线", "档案库密集架分区示意"),
    "seating": ("婚礼主宴区宾客席位安排", "轴流通风机转子安装示意"),
    "cross_marks": ("报告厅天花筒灯点位", "淋浴间地面找坡及排水口定位"),
}


def symbols(kind, angle, crossed=False):
    """Return a field of symbols with a deliberately noisy initial class."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    mat = np.array([[c, -s], [s, c]])
    shapes = []
    for x in (160, 400, 640):
        for y in (160, 370):

            def point(a, b, center=(x, y)):
                return mat @ [a, b] + center

            if kind == "parking":
                for u in (-72, -24, 24, 72):
                    shapes.append(line(point(u, -52), point(u, 52), "bed"))
                    if u < 72:
                        shapes.append(line(point(u, 52), point(u + 48, -52), "bed"))
                        if crossed:
                            shapes.append(line(point(u, -52), point(u + 48, 52), "bed"))
                for v in (-52, 52):
                    shapes.append(line(point(-72, v), point(72, v), "bed"))
            elif kind == "seating":
                shapes.append(circle(x, y, 25, "annotation"))
                for a in np.arange(6) * math.pi / 3:
                    u = np.array([math.cos(a), math.sin(a)])
                    v = np.array([-u[1], u[0]])
                    points = [
                        point(*(u * (40 + d) + v * e))
                        for d, e in [(6, 7), (-6, 7), (-6, -7), (6, -7), (6, 7)]
                    ]
                    shapes.extend(chain(points, "toilet"))
            else:
                shapes.append(circle(x, y, 11, "sink"))
                shapes.append(line(point(-14, 0), point(14, 0), "sink"))
                shapes.append(line(point(0, -14), point(0, 14), "sink"))
    return [
        dict(p, id=i, bbox=_prim_bbox(p), cluster_id="") for i, p in enumerate(shapes)
    ]


def prepare(root, prims, title, give_ocr):
    primary = root / "primary"
    primary.mkdir(parents=True)
    raster = Image.new("L", (800, 530), 255)
    context = ImageDraw.Draw(raster)
    context.text((38, 12), title, fill=0, font=_get_pil_font(25))
    gray = np.array(raster)
    mask = gray < 220
    for p in prims:
        draw_prim(gray, p, 0, 0, 1, (0, 0, 0), 1)
    image = root / "drawing.png"
    cv2.imwrite(str(image), gray)
    cv2.imwrite(str(primary / "text_mask.png"), mask.astype(np.uint8) * 255)
    raw = [dict(p, semantic="") for p in prims]
    texts = (
        [
            {
                "text": title,
                "tight": [38, 12, 38 + 25 * len(title), 40],
                "cx": 170,
                "cy": 24,
                "font_size": 25,
            }
        ]
        if give_ocr
        else []
    )
    (root / "raw.json").write_text(json.dumps(raw))
    (primary / "primitives.json").write_text(
        json.dumps(
            {"primitives": prims, "geo_meta": {"drawing_subtype": "architectural"}}
        )
    )
    (primary / "ocr_texts.json").write_text(json.dumps({"texts": texts}))
    emit_svg_v4(gray.shape[1], gray.shape[0], prims, texts, root / "baseline.svg")
    check = verify_svg_v4(
        root / "baseline.svg",
        gray,
        primary,
        prims=prims,
        tmask=mask,
        render_images=False,
    )
    (primary / "pipeline_v4_summary.json").write_text(
        json.dumps({"verification": check})
    )
    # The same geometry filters run in both arms. Never use the expected
    # answer or proposed classes as inputs to either decision.
    options = {
        "parking": parking(gray, raw, prims, texts),
        "seating": round_seating(gray, prims),
        "cross_marks": cross_marks(gray, prims),
    }
    return image, sorted(k for k, v in options.items() if v)


def cases(transfer=False):
    names = TRANSFER_TITLES if transfer else TITLES
    angles = (30, 45, 75) if transfer else ANGLES
    for key, titles in names.items():
        for angle in angles:
            ps = symbols(key, angle)
            for n, title in enumerate(titles):
                yield ps, title, key, angle, n == 0
    for angle in angles:
        yield (
            symbols("parking", angle, True),
            "客梯及消防梯井道详图" if transfer else "电梯井道平面布置",
            "parking",
            angle,
            False,
        )


def metrics(rows, key):
    tp = fp = fn = tn = 0
    for r in rows:
        if r["positive"]:
            tp += int(r["kind"] in r[key])
            fn += int(r["kind"] not in r[key])
        else:
            tn += int(not r[key])
        fp += len(set(r[key]) - ({r["kind"]} if r["positive"] else set()))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "exact": sum(
            sorted(r[key]) == ([r["kind"]] if r["positive"] else []) for r in rows
        ),
    }


class PairedPlanner(Planner):
    """Reuse only the verified discovery request. Never read the previous label."""

    def __init__(self, client, prior):
        super().__init__(client, 2)
        if prior["model"] != client.config.model or not prior["calls"]:
            raise ReplayMismatch("Need a matched DeepSeek discovery")
        self.discovery = prior["calls"][0]
        if self.discovery["step"] != "search" or not self.discovery["ok"]:
            raise ReplayMismatch("Missing successful discovery")

    def ask(self, name, prompt, images):
        if self.calls:
            return super().ask(name, prompt, images)
        frozen = Planner(None, 1, [self.discovery])
        answer = frozen.ask(name, prompt, images)
        self.calls.extend(frozen.calls)
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--share-search",
        type=Path,
        help="Use the same first DeepSeek decision and only rerun confirmation",
    )
    parser.add_argument(
        "--purpose",
        action="store_true",
        help="Require functional context at confirmation",
    )
    parser.add_argument(
        "--transfer", action="store_true", help="Different titles and drawing angles"
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Also supply the title as a perfect OCR record",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument(
        "--deepseek", action="store_true", help="Send synthetic examples to DeepSeek"
    )
    args = parser.parse_args()
    if args.share_search and not (args.deepseek and args.purpose):
        parser.error("--share-search applies to live purpose comparisons only")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a fresh output directory")
    archive = args.out / "traces"
    archive.mkdir(parents=True)
    client = deepseek_client() if args.deepseek else None
    rows = []
    for index, (prims, title, kind, angle, positive) in enumerate(cases(args.transfer)):
        name = f"case{index:02d}"
        work = args.out / "work" / name
        prior = (
            json.loads((args.replay / "traces" / (name + ".json")).read_text())
            if args.replay
            else None
        )
        image, all_tools = prepare(work, prims, title, args.text)
        model = prior["model"] if prior else client.config.model
        if args.share_search:
            path = args.share_search / "traces" / (name + ".json")
            planner = PairedPlanner(client, json.loads(path.read_text()))
        else:
            planner = Planner(client, 2, prior["calls"] if prior else None)
        tr = execute(
            image,
            work,
            work,
            planner,
            purpose=args.purpose,
        )
        tr["model"] = model
        if args.share_search or (prior and prior.get("reused_search")):
            tr["reused_search"] = True
        if prior and any(
            prior[k] != tr[k]
            for k in ("policy", "source_sha256", "stages", "accepted", "tools")
        ):
            raise ValueError("Replay mismatch for " + name)
        (archive / (name + ".json")).write_text(
            json.dumps(tr, indent=2, ensure_ascii=False)
        )
        row = {
            "case": name,
            "kind": kind,
            "degrees": angle,
            "title": title,
            "positive": positive,
            "all": all_tools,
            "model": tr["accepted"],
            "requests": len(tr["calls"]),
            "fallback": tr["fallback"],
        }
        rows.append(row)
        print(
            name,
            title,
            angle,
            all_tools,
            "=>",
            tr["accepted"],
            "fallback",
            tr["fallback"],
            flush=True,
        )
    summary = {k: metrics(rows, k) for k in ("all", "model")}
    data = {"perfect_ocr": args.text, "model": model, "summary": summary, "cases": rows}
    if args.transfer or args.purpose:
        data.update(transfer=args.transfer, purpose=args.purpose)
    (args.out / "results.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2)
    )
    print(summary)
    if args.replay and data != json.loads((args.replay / "results.json").read_text()):
        raise ValueError("Different experiment results")


if __name__ == "__main__":
    main()
