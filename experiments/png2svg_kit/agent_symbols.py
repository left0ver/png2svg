"""Find repeated objects without a template library or a seed label.

A family is inferred from this drawing alone. Separate components must have
similar physical dimensions and pass a symmetric bitmap comparison to the
same exemplar. No transitive propagation to a neighbour of a neighbour.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from svg_compiler_v4 import draw_prim

OBJECTS = {
    "chair",
    "bed",
    "table",
    "sofa",
    "sink",
    "toilet",
    "urinal",
    "bathtub",
    "squat_toilet",
    "other_plumbing_fixture",
    "parking_space",
    "fire_hydrant",
    "drain",
}
EDITABLE = OBJECTS | {"", "annotation"}


@dataclass
class Symbol:
    ids: list[int]
    box: tuple
    mask: np.ndarray
    sides: tuple
    angle: float
    fill: float

    @property
    def center(self):
        x, y, r, b = self.box
        return ((x + r) / 2, (y + b) / 2)


def _anchor(p):
    if p["type"] == "line":
        return p["x1"], p["y1"]
    if p["type"] == "circle":
        return p["cx"] + p["r"], p["cy"]
    return p["sx"], p["sy"]


def components(prims, shape):
    """Read only compact objects, ignoring long connecting axes and walls."""
    canvas = np.zeros(shape[:2], np.uint8)
    pool = []
    for p in prims:
        if p.get("deleted") or p["semantic"] not in EDITABLE:
            continue
        x, y, r, b = p["bbox"]
        if max(r - x, b - y) > 215:
            continue
        draw_prim(canvas, p, 0, 0, 1.0, (255, 255, 255), 3)
        pool.append(p)
    _, index, stats, _ = cv2.connectedComponentsWithStats(canvas)
    groups = defaultdict(list)
    for p in pool:
        x, y = map(round, _anchor(p))
        if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0] and index[y, x]:
            groups[int(index[y, x])].append(p)
    result = []
    for gid, items in groups.items():
        if not 3 <= len(items) <= 185:
            continue
        x, y, w, h, _ = map(int, stats[gid])
        if min(w, h) < 12 or max(w, h) > 365:
            continue
        if not any(p["type"] != "line" for p in items) and len(items) < 5:
            continue
        tile = (index[y : y + h, x : x + w] == gid).astype(np.uint8)
        coords = cv2.findNonZero(tile)
        _, (a, b), angle = cv2.minAreaRect(coords)
        if a > b:
            a, b, angle = b, a, angle + 90
        if a < 10 or b > 4.2 * a:
            continue
        fill = cv2.contourArea(cv2.convexHull(coords)) / max(1, a * b)
        mask = np.zeros((56, 56), np.uint8)
        scale = 50 / max(w, h)
        for p in items:
            draw_prim(
                mask,
                p,
                x - (56 / scale - w) / 2,
                y - (56 / scale - h) / 2,
                scale,
                (255, 255, 255),
                1,
            )
        result.append(
            Symbol(
                [p["id"] for p in items],
                (x, y, x + w, y + h),
                mask > 90,
                (a, b),
                angle % 180,
                fill,
            )
        )
    return result


def variants(mask):
    turn = mask
    for _ in range(4):
        yield turn
        yield np.fliplr(turn)
        turn = np.rot90(turn)


def matches(left, right):
    if any(
        abs(a - b) > max(3, 0.12 * max(a, b)) for a, b in zip(left.sides, right.sides)
    ):
        return False
    if min(len(left.ids), len(right.ids)) * 2 < max(len(left.ids), len(right.ids)):
        return False
    a, b = left.mask, right.mask
    na, nb = np.count_nonzero(a), np.count_nonzero(b)
    if min(na, nb) < 0.76 * max(na, nb):
        return False
    # A literal overlap check plus bidirectional one-pixel tolerance.
    kernel = np.ones((3, 3), np.uint8)
    exa = cv2.dilate(a.astype(np.uint8), kernel).astype(bool)
    exb = cv2.dilate(b.astype(np.uint8), kernel).astype(bool)
    for v, w in zip(variants(b), variants(exb)):
        if np.count_nonzero(a & v) < 0.30 * (na + nb):
            continue
        if (
            np.count_nonzero(exa & v) >= 0.89 * nb
            and np.count_nonzero(a & w) >= 0.89 * na
        ):
            return True
    return False


def find_families(prims, shape):
    clusters = []
    for item in sorted(components(prims, shape), key=lambda x: -len(x.ids)):
        for group in clusters:
            if matches(group[0], item):
                group.append(item)
                break
        else:
            clusters.append([item])
    return sorted(
        (g for g in clusters if len(g) >= 3 and sum(len(obj.ids) for obj in g) >= 18),
        key=lambda g: -sum(len(obj.ids) for obj in g),
    )


def _example(gray, prims, symbol):
    x, y, r, b = symbol.box
    side = max(95, 2.25 * max(r - x, b - y))
    cx, cy = symbol.center
    x0, y0 = cx - side / 2, cy - side / 2
    size = 234
    scale = size / side
    affine = np.float32([[scale, 0, -scale * x0], [0, scale, -scale * y0]])
    raw = cv2.warpAffine(gray, affine, (size, size), borderValue=255)
    overlay = cv2.cvtColor(cv2.addWeighted(raw, 0.5, raw, 0, 125), cv2.COLOR_GRAY2BGR)
    for i in symbol.ids:
        draw_prim(overlay, prims[i], x0, y0, scale, (12, 28, 231), 2)
    return np.hstack((cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), overlay))


def symbol_sheet(gray, prims, groups, path, prefix=""):
    """Show the first and spatially most distant representatives with context."""
    rows = []
    available = {}
    for number, group in enumerate(groups, 1):
        key = f"{prefix}S{number}"
        ids = [i for s in group for i in s.ids]
        if any(
            prims[i].get("deleted") or prims[i]["semantic"] not in EDITABLE for i in ids
        ):
            continue
        labels = Counter(prims[i]["semantic"] or "unclassified" for i in ids)
        first = group[0]
        other = max(
            group[1:],
            key=lambda s: sum((a - b) ** 2 for a, b in zip(first.center, s.center)),
        )
        row = np.hstack([_example(gray, prims, s) for s in (first, other)])
        row = cv2.copyMakeBorder(
            row, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(245, 245, 245)
        )
        msg = f"{key}  x{len(group)}    SOURCE | TARGET (red)    " + "  ".join(
            f"{k}={v}" for k, v in labels.most_common(4)
        )
        cv2.putText(
            row,
            msg,
            (6, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (20, 25, 35),
            1,
            cv2.LINE_AA,
        )
        rows.append(row)
        available[key] = {
            "ids": ids,
            "labels": dict(labels),
            "instances": len(group),
            "boxes": [s.box for s in group],
        }
        if len(rows) == 5:
            break
    if rows and not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError("Symbol preview unavailable")
    return available


def symbol_edits(action, prims, families):
    family = action.get("family")
    label = action.get("label")
    if not isinstance(family, str) or family not in families:
        raise ValueError("Family is not in the current symbol sheet")
    if (
        action.get("confidence") != "high"
        or not isinstance(label, str)
        or label not in OBJECTS | {"unknown"}
    ):
        raise ValueError("An explicit high-confidence object or unknown is required")
    item = families[family]
    if len(set(item["labels"]) & OBJECTS) > 1:
        raise ValueError("Mixed object families need separate inspection")
    ids = item["ids"]
    if any(
        prims[i].get("deleted") or prims[i]["semantic"] not in EDITABLE for i in ids
    ):
        raise ValueError("Some originals are unavailable")
    target = label if label != "unknown" else ""
    return {
        i: target
        for i in ids
        if prims[i]["semantic"] != target
        and (target or prims[i]["semantic"] in OBJECTS)
    }
