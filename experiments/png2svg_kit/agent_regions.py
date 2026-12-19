"""Regional CAD operations. All geometry comes from the image and the solvers.

Regions address the input canvas in pixels. Only strokes wholly inside the
requested window can be edited. Padding supplies context, never write access.
"""

from __future__ import annotations

import re
from collections import Counter

import cv2
import numpy as np
from agent_parking import parking_changes
from semantic_v4 import SEMANTIC_ROUTES, _detect_geometric_stairs, predict_semantics_v4
from svg_compiler_v4 import TARGET_SEMANTICS, draw_prim
from vector_features import find_parallel_line_pairs

BACKGROUND = {"", "annotation"}
FOCUS = TARGET_SEMANTICS - {"grid"}
RAILS = {"wall", "glass", "concrete_beam", "steel_beam"}


def cell_box(cells, shape):
    """Use the same eight columns / six rows at every rendering scale."""
    h, w = shape[:2]
    if (
        not isinstance(cells, list)
        or not 1 <= len(cells) <= 24
        or not all(
            isinstance(c, str)
            and len(c) == 2
            and c[0] in "ABCDEFGH"
            and c[1] in "123456"
            for c in cells
        )
    ):
        raise ValueError("Specify cells A1..H6 for one rectangle")
    cols = [ord(c[0]) - ord("A") for c in cells]
    rows = [int(c[1]) - 1 for c in cells]
    if (max(cols) - min(cols) + 1) * (max(rows) - min(rows) + 1) > 24:
        raise ValueError("Select at most half of the sheet")
    return parse_box(
        [
            w * min(cols) / 8,
            h * min(rows) / 6,
            w * (max(cols) + 1) / 8,
            h * (max(rows) + 1) / 6,
        ],
        shape,
    )


def mark_cells(path, height):
    panel = cv2.imread(str(path))
    width = panel.shape[1]
    for col in range(8):
        x = round(width * col / 8)
        if col:
            cv2.line(panel, (x, 0), (x, height - 1), (220, 192, 145), 1)
    for row in range(6):
        y = round(height * row / 6)
        if row:
            cv2.line(panel, (0, y), (width - 1, y), (220, 192, 145), 1)
        for col in range(8):
            x = round(width * col / 8)
            cv2.rectangle(panel, (x, y), (x + 28, y + 17), (175, 83, 12), -1)
            cv2.putText(
                panel,
                f"{chr(65 + col)}{row + 1}",
                (x + 3, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    if not cv2.imwrite(str(path), panel):
        raise OSError("Grid preview unavailable")


def gap_cells(prims, shape):
    h, w = shape[:2]
    counts = Counter()
    for p in prims:
        if p.get("deleted") or p["semantic"] or p["type"] == "circle":
            continue
        l, t, r, b = p["bbox"]
        i, j = int((l + r) * 4 / w), int((t + b) * 3 / h)
        if 0 <= i < 8 and 0 <= j < 6:
            counts[f"{chr(65 + i)}{j + 1}"] += 1
    return dict(counts.most_common(14))


def parse_box(value, shape):
    h, w = shape[:2]
    if (
        not isinstance(value, list)
        or len(value) != 4
        or not all(type(n) in (float, int) and 0 <= n <= max(h, w) for n in value)
    ):
        raise ValueError("Use [left,top,right,bottom] in source pixels")
    x, y, r, b = map(round, value)
    if (
        r > w
        or b > h
        or r - x < 24
        or b - y < 24
        or (r - x) * (b - y) > (w * h / 2 + w + h)
    ):
        raise ValueError("Invalid region bounds or area exceeds half the sheet")
    return x, y, r, b


def inside(box, p):
    l, t, r, b = p["bbox"]
    return box[0] <= l and box[1] <= t and r <= box[2] and b <= box[3]


def context(box, shape, pad):
    x, y, r, b = box
    return (
        max(x - pad, 0),
        max(y - pad, 0),
        min(r + pad, shape[1]),
        min(b + pad, shape[0]),
    )


def shift_primitive(p, idx, x, y):
    q = dict(p, id=idx, semantic="", cluster_id="")
    for k in ("x1", "x2", "cx", "sx", "ex"):
        if k in q:
            q[k] -= x
    for k in ("y1", "y2", "cy", "sy", "ey"):
        if k in q:
            q[k] -= y
    q["bbox"] = [a - offset for a, offset in zip(p["bbox"], (x, y, x, y))]
    return q


def rescan(gray, mask, texts, prims, box, route, focus):
    """Recompute local axes, envelope AND detection on the padded crop.

    Match by source ID, not by indices from another solver's mutated drawing.
    Splits, new primitives and deletions in the crop are deliberately local.
    """
    if route not in SEMANTIC_ROUTES:
        raise ValueError("Unknown specialist")
    x, y, r, b = outer = context(box, gray.shape, 112)
    source = [p for p in prims if not p.get("deleted") and inside(outer, p)]
    if len(source) < 6:
        return {}
    local = [shift_primitive(p, i, x, y) for i, p in enumerate(source)]
    original = [tuple(q["bbox"]) for q in local]
    nearby = [
        dict(t, cx=t["cx"] - x, cy=t["cy"] - y)
        for t in texts
        if x <= t["cx"] < r and y <= t["cy"] < b and not t.get("deleted")
    ]
    result = predict_semantics_v4(
        local,
        cv2.cvtColor(gray[y:b, x:r], cv2.COLOR_GRAY2BGR),
        nearby,
        drawing_type=route,
        tmask=mask[y:b, x:r].copy(),
    )
    edits = {}
    for i, sem in result["auto_labels"].items():
        if i >= len(source) or sem not in focus:
            continue
        p, q = source[i], local[i]
        if q.get("deleted") or tuple(q["bbox"]) != original[i] or not inside(box, p):
            continue
        if p["semantic"] in BACKGROUND:
            edits[p["id"]] = sem
    return edits


def extend_pairs(prims, box, focus, thickness):
    """Recover the unlabeled mate of a confirmed wall, glazing or beam."""
    ids = [
        p["id"]
        for p in prims
        if not p.get("deleted")
        and p["type"] == "line"
        and inside(box, p)
        and p["semantic"] in BACKGROUND | focus
    ]
    votes = {}
    for i, j, gap, overlap in find_parallel_line_pairs(
        prims, ids, min_gap=2.0, max_gap=42.0, min_overlap=14, ang_tol_deg=1.5
    ):
        source, target = prims[i], prims[j]
        if source["semantic"] in BACKGROUND:
            source, target = target, source
        sem = source["semantic"]
        if sem not in focus or target["semantic"] not in BACKGROUND:
            continue
        if overlap < 0.87 * target["length"]:
            continue
        if sem == "glass":
            if gap > min(14, thickness * 1.25):
                continue
        elif abs(gap - thickness) > max(2, thickness * 0.22):
            continue
        votes.setdefault(target["id"], set()).add(sem)
    return {i: next(iter(labels)) for i, labels in votes.items() if len(labels) == 1}


def parking_rows(prims, box):
    """Find repeated rotated parking bays with vehicle detail between dividers.

    Restrict labels to physical bay boundaries. A row must have several parallel
    dividers with a consistent pitch and detailed symbols in adjacent bays.
    """
    pool = [
        p
        for p in prims
        if not p.get("deleted") and inside(box, p) and p["semantic"] in BACKGROUND
    ]
    dividers = [p for p in pool if p["type"] == "line" and p["length"] >= 46]
    if len(dividers) < 3:
        return {}
    centers = np.array(
        [
            [(p["bbox"][0] + p["bbox"][2]) / 2, (p["bbox"][1] + p["bbox"][3]) / 2]
            for p in pool
            if max(p["bbox"][2] - p["bbox"][0], p["bbox"][3] - p["bbox"][1]) < 80
        ]
    )
    if len(centers) < 16:
        return {}
    result = {}
    for base in dividers:
        origin = np.array([base["x1"], base["y1"]])
        length = base["length"]
        unit = (np.array([base["x2"], base["y2"]]) - origin) / length
        normal = np.array([-unit[1], unit[0]])
        aligned = []
        for p in dividers:
            if not 0.84 * length <= p["length"] <= 1.16 * length:
                continue
            a, b = np.array([[p["x1"], p["y1"]], [p["x2"], p["y2"]]]) - origin
            if (
                abs((a - b) @ normal) > 0.045 * length
                or abs((a + b) @ unit - length) > 0.24 * length
            ):
                continue
            aligned.append(((a + b) @ normal / 2, p["id"]))
        aligned.sort()
        if len(aligned) < 3:
            continue
        along, across = (centers - origin) @ unit, (centers - origin) @ normal
        for (u, i), (v, j), (w, k) in zip(aligned, aligned[1:], aligned[2:]):
            pitch = (w - u) / 2
            if (
                not 0.33 * length <= pitch <= 0.68 * length
                or abs(v - u - pitch) > 0.14 * pitch
            ):
                continue
            interior = (along > 0.05 * length) & (along < 0.95 * length)
            if all(
                np.count_nonzero(interior & (across > lo + 2) & (across < hi - 2)) >= 8
                for lo, hi in ((u, v), (v, w))
            ):
                result.update(dict.fromkeys((i, j, k), "parking_space"))
    return result


def region_labels(action, gray, mask, texts, prims, meta, box, raw=None):
    tool = action["tool"]
    route = action.get("route")
    structural = meta.get("drawing_subtype", "").startswith("structural_")
    pure_frame = structural and meta["drawing_subtype"] != "structural_hybrid"
    if pure_frame and (
        tool in ("stairs", "parking")
        or (tool == "rescan" and route in ("architectural", "structural_hybrid"))
    ):
        x, y, r, b = box
        rooms = any(
            not t.get("deleted")
            and x <= t["cx"] <= r
            and y <= t["cy"] <= b
            and re.search(
                r"机房|前室|卫生间|客房|卧室|办公室|电梯厅|车库|停车|坡道|楼梯间",
                t["text"],
            )
            for t in texts
        )
        if not rooms:
            raise ValueError("Room scan needs local room evidence on structural sheets")
    if tool == "parking":
        garage = any(
            re.search("车库|车位|停车场|汽车坡道", t["text"])
            for t in texts
            if not t.get("deleted")
        )
        changes = parking_changes(raw, prims, gray.shape, box, garage_cue=garage)
        if garage or changes:
            for i, sem in parking_rows(prims, box).items():
                changes.setdefault(i, sem)
        return changes
    if tool == "stairs":
        skip = {
            p["id"]
            for p in prims
            if p.get("deleted")
            or not inside(box, p)
            or p["semantic"] not in BACKGROUND | {"stairs"}
        }
        hits = _detect_geometric_stairs(prims, skip, box, texts)
        return {
            i: "stairs"
            for i in hits
            if i not in skip and prims[i]["semantic"] in BACKGROUND
        }
    focus = action.get("focus")
    if (
        not isinstance(focus, list)
        or not 1 <= len(focus) <= 4
        or any(not isinstance(s, str) or s not in FOCUS for s in focus)
    ):
        raise ValueError("Provide 1 to 4 valid focus labels")
    if tool == "extend":
        if not set(focus) <= RAILS:
            raise ValueError(
                "Only wall, glass, concrete_beam or steel_beam can be extended"
            )
        return extend_pairs(prims, box, set(focus), meta["dominant_thickness_px"])
    if tool == "rescan" and isinstance(route, str):
        # Cropping can turn hatching into stairs or footings into openings.
        # New categories need a separate visual or object-specific decision.
        known = set(summary(prims))
        targets = set(focus) & known
        if not targets:
            raise ValueError("Use targeted object tools or inspect to add a new class")
        return rescan(gray, mask, texts, prims, box, route, targets)
    raise ValueError("Unknown regional operation")


def crop_preview(gray, region, highlighted, label):
    """Original / affected strokes, including evidence beyond the write window."""
    x, y, r, b = context(region, gray.shape, 30)
    scale = min(500 / (r - x), 280 / (b - y), 3.0)
    shape = (round((r - x) * scale), round((b - y) * scale))
    crop = gray[y:b, x:r]
    if scale < 0.5:
        crop = cv2.erode(crop, np.ones((2, 2), np.uint8))
    patch = cv2.resize(
        crop, shape, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    left = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    right = cv2.addWeighted(left, 0.45, left, 0, 140)
    for p in highlighted:
        draw_prim(right, p, x, y, scale, (0, 40, 225))
    row = np.full((shape[1] + 25, 1010, 3), 250, np.uint8)
    row[25:, : shape[0]] = left
    row[25:, 505 : 505 + shape[0]] = right
    cv2.putText(
        row,
        label[:110],
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    return row


def summary(prims):
    return dict(
        Counter(p["semantic"] or "unclassified" for p in prims if not p.get("deleted"))
    )
