"""Reassign orphaned strokes after a fitted object has claimed its real parts.

Only existing, visible, single-owner line segments are eligible. Recognition
receives the original image with and without a highlight, never the prior label.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from cad_blocks import Proposal
from svg_compiler_v4 import draw_prim

ROLES = {"wall", "stairs", "concrete_column", "elevator", "opening", "annotation"}
RELATIONS = {
    "fixed_enclosure": "wall",
    "step_or_break": "stairs",
    "column_outline": "concrete_column",
    "moving_part": "elevator",
    "hole_boundary": "opening",
    "dimension": "annotation",
}
RELATION_PROMPT = """识别建筑图中每行红色线组与周围线条的物理关系。左侧是原始平面图，
右侧同一区域仅目标线涂红。图纸可能旋转。逐行辨认目标，先看红线的端点、平行线和围合范围。
假设把平面图里的可动设备搬走，红线所表示的构件是否仍固定在楼板上？哪一项与实际轮廓最相符？
fixed_enclosure 固定围护或分隔，包括外墙、井道内外壁、共用隔墙、开口返边。
step_or_break 梯段的踏步、折断斜线或梯梁。column_outline 方形或矩形柱截面，
在两方向轴线交会处独立闭合，常与周围其他柱截面重复，注意辨认有无连续墙线穿过。
moving_part 随设备移动的轿厢、配重、推拉门扇。hole_boundary 板洞边界。
dimension 尺寸引线或文字标注。含义不明、多种关系混杂或不属于上述任何一项为 unsure。
不推测画面以外的信息。只返回 JSON 对象，objects 数组逐行给出 id 如 R1，
detail 可见的连接、交叉或闭合特征，class 以上英文关系之一，confidence 为 high 或 low。"""
PROMPT = """判断建筑平面图中每行红色线段实际描绘的对象。每行是一个独立的待判线组。
左侧为原图，右侧为同一区域，红色高亮是要判断的笔画。图纸可能倾斜。
只判断红色线条本身，不能只认最近的物体。结合相邻的黑色线条，查明红线连接到哪种构件。
选 wall 墙体的边界及洞口返边，stairs 楼梯梯段或折断线，concrete_column 混凝土柱轮廓，
elevator 电梯轿厢及活动部件，opening 板洞边线，annotation 尺寸或文字标注。
无法判断、同一行混合多类、或目标不在上述范围，一律选 unsure。不要推测被遮挡的内容。
仅返回 JSON 对象，objects 数组逐行含 id（如 R1）、detail（可观察的连接关系）、
class（以上一类）、confidence（high 或 low），不得给出坐标。"""


@dataclass(frozen=True)
class Residue:
    ids: tuple[int, ...]
    box: tuple[int, int, int, int]
    scale: float
    angle: float


def near_cabin(p, car):
    x, y, r, b = p["bbox"]
    a, c, d, e = car.box
    s = max(d - a, e - c)
    return max(abs(x + r - a - d), abs(y + b - c - e)) * 0.5 / s


def residuals(shape, prims, props):
    """Isolate connected pieces near confirmed cabins, leaving sub-stroke noise alone."""
    cars = [p for p in props if p.kind == "cabin"]
    if not cars:
        return []
    taken = {i for p in props for i in (*p.remove, *p.labels)}
    canvas = np.zeros(shape, np.uint8)
    pool = []
    for p in prims:
        if (
            p.get("deleted")
            or p["id"] in taken
            or p["semantic"] != "elevator"
            or p["type"] != "line"
        ):
            continue
        car = min(cars, key=lambda q: near_cabin(p, q))
        s = max(p["length"] for p in car.add[:4])
        if near_cabin(p, car) > 0.98 or p["length"] > 2.0 * s:
            continue
        draw_prim(canvas, p, 0, 0, 1, (255,) * 3, 4)
        pool.append((p, car, s))
    if not pool:
        return []
    _, index, stats, _ = cv2.connectedComponentsWithStats(canvas)
    groups = defaultdict(list)
    for p, car, s in pool:
        x, y = round(p["x1"]), round(p["y1"])
        if 0 <= x < shape[1] and 0 <= y < shape[0] and index[y, x]:
            groups[int(index[y, x])].append((p, car, s))
    rows = []
    for ident, batch in sorted(groups.items()):
        x, y, w, h, _ = map(int, stats[ident])
        _, car, s = batch[0]
        if (
            max(v["length"] for v, _, _ in batch) < max(9, s * 0.12)
            or max(w, h) > s * 4.2
        ):
            continue
        edge = car.add[0]
        angle = math.atan2(edge["y2"] - edge["y1"], edge["x2"] - edge["x1"])
        rows.append(
            Residue(tuple(p["id"] for p, _, _ in batch), (x, y, x + w, y + h), s, angle)
        )
    return rows


def sheet(gray, prims, groups, path):
    rows = []
    for i, group in enumerate(groups):
        x, y, r, b = group.box
        side = max(2.7 * group.scale, 1.65 * max(r - x, b - y), 110)
        size = 440
        scale = size / side
        l, t = (x + r - side) / 2, (y + b - side) / 2
        roi = cv2.warpAffine(
            gray,
            np.float32([[scale, 0, -scale * l], [0, scale, -scale * t]]),
            (size, size),
            borderValue=255,
        )
        base = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        view = base.copy()
        for j in group.ids:
            draw_prim(view, prims[j], l, t, scale, (26, 32, 228), 3)
        row = cv2.copyMakeBorder(
            np.hstack((base, view)),
            28,
            0,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(246, 246, 246),
        )
        cv2.putText(
            row,
            f"R{i + 1}   Source                                      Selected strokes",
            (12, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        rows.append(row)
    if not rows or not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError("Cannot draw residual contact sheet")


def read_roles(response, n, *, relations=False):
    fallback = [None] * n
    rows = response.get("objects") if isinstance(response, dict) else None
    if not isinstance(rows, list) or len(rows) != n:
        return fallback
    ids = {f"R{i + 1}": i for i in range(n)}
    out = fallback.copy()
    for r in rows:
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("id"), str)
            or r["id"] not in ids
        ):
            return fallback
        k = ids.pop(r["id"])
        if (
            r.get("confidence") == "high"
            and isinstance(r.get("detail"), str)
            and r["detail"].strip()
            and isinstance(r.get("class"), str)
        ):
            role = RELATIONS.get(r["class"]) if relations else r["class"]
            if role in ROLES:
                out[k] = role
    return out


def classify(gray, prims, groups, planner, folder, *, relations=False):
    answers = []
    for j in range(0, len(groups), 3):
        block = groups[j : j + 3]
        if planner.remaining:
            path = folder / f"residuals_{j}.png"
            sheet(gray, prims, block, path)
            reply = planner.ask(
                "identify", RELATION_PROMPT if relations else PROMPT, [path]
            )
            answers.extend(read_roles(reply, len(block), relations=relations))
        else:
            answers.extend([None] * len(block))
    return answers


def geometric_role(prims, group):
    """Blind control using straightness and nearby predicted stair runs."""
    items = [prims[i] for i in group.ids]
    x, y, r, b = group.box
    longest = max(items, key=lambda p: p["length"])
    u = math.atan2(longest["y2"] - longest["y1"], longest["x2"] - longest["x1"])
    off = abs((u - group.angle + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    if off > math.radians(18):
        for p in prims:
            if p.get("deleted") or p["semantic"] != "stairs":
                continue
            a, c, d, e = p["bbox"]
            if max(x - d, y - e, a - r, c - b) < 0.22 * group.scale:
                return "stairs"
        return None
    if (
        4 <= len(items) <= 8
        and min(r - x, b - y) >= 0.76 * max(r - x, b - y)
        and max(r - x, b - y) < 0.6 * group.scale
    ):
        pts = np.array(
            [[(q["x1"], q["y1"]), (q["x2"], q["y2"])] for q in items], np.float32
        )
        area = cv2.contourArea(cv2.convexHull(pts.reshape(-1, 2)))
        perimeter = sum(q["length"] for q in items)
        if (
            area > 0.045 * perimeter**2
            and min(q["length"] for q in items) > 0.40 * longest["length"]
        ):
            return "concrete_column"
    if longest["length"] > 0.36 * group.scale:
        return "wall"
    return None


def transfer(prims, groups, roles, mode):
    existing = {p["semantic"] for p in prims if not p.get("deleted")}
    chosen = []
    for group, role in zip(groups, roles, strict=True):
        if mode == "suppress":
            role = "annotation"
        elif mode == "walls":
            role = "wall"
        elif mode == "rules":
            role = geometric_role(prims, group)
        elif mode != "model":
            raise ValueError("Unexpected ownership mode")
        if not isinstance(role, str) or role not in ROLES or role == "elevator":
            continue
        if role != "annotation" and role not in existing:
            continue
        if any(
            prims[i].get("deleted") or prims[i]["semantic"] != "elevator"
            for i in group.ids
        ):
            continue
        chosen.append(
            Proposal("ownership", group.box, labels=dict.fromkeys(group.ids, role))
        )
    return chosen


def refine_lifts(shape, prims, proposals):
    """Combine corroborated assemblies with purely local ownership decisions."""
    groups = residuals(shape, prims, proposals)
    return [*proposals, *transfer(prims, groups, [None] * len(groups), "rules")]
