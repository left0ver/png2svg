"""Find crossed frames directly in the raster and reconstruct visible lift assemblies.

An X alone cannot tell a shaft from a lift. Discovery is deliberately blind to
all existing classifications. The downstream reader specifies the function and
the arrangement of parts, never their drawing coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from agent_assemblies import local_fidelity
from agent_planner import compact, drawing_cues
from cad_blocks import Proposal, chain, line
from svg_compiler_v4 import render_original_with_grid
from vector_features import estimate_dominant_axes

SIDES = ("right", "bottom", "left", "top")


def basis(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def plan_angle(prims):
    """Estimate a subdegree drawing direction using long lines only."""
    primary = math.radians(estimate_dominant_axes(prims)[0])
    errors = []
    for p in prims:
        if p["type"] != "line" or p["length"] < 60 or p.get("deleted"):
            continue
        a = math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"])
        error = (a - primary + math.pi / 4) % (math.pi / 2) - math.pi / 4
        if abs(error) < math.radians(2.5):
            errors.append((error, p["length"]))
    # Axis estimation snaps near-horizontal smoothed bins to zero. Recenter
    # on the weighted median if a majority of the long lines lie beyond the
    # normal 1.35° refinement radius, then refine using inliers only.
    radius = math.radians(1.35)
    total = sum(length for _, length in errors)
    center = weight = 0
    for value, length in sorted(errors):
        weight += length
        if 2 * weight >= total:
            if abs(value) >= radius:
                center = value
            break
    inliers = [(e, w) for e, w in errors if abs(e - center) < radius]
    return primary + sum(e * w for e, w in inliers) / max(1, sum(w for _, w in inliers))


@dataclass
class Frame:
    center: np.ndarray
    axes: np.ndarray
    width: float
    height: float
    support: float

    def at_side(self, side):
        i = SIDES.index(side)
        w, h = (self.height, self.width) if i % 2 else (self.width, self.height)
        return Frame(
            self.center, self.axes @ basis(i * math.pi / 2), w, h, self.support
        )

    def global_points(self, pts):
        return self.center + np.asarray(pts) @ self.axes.T

    def local(self, pts):
        return (np.asarray(pts) - self.center) @ self.axes

    def view(self, gray, shape, start, step):
        x, y = self.global_points(start)
        affine = np.column_stack((self.axes * step, [x, y]))
        return cv2.warpAffine(
            gray,
            affine,
            shape,
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            borderValue=255,
        )


def _read(gray, points):
    source = np.asarray(points, np.float32)
    v = cv2.remap(gray, source, None, cv2.INTER_LINEAR, borderValue=255)
    return 1 - v.astype(float) / 255


def _peak(profile, coords, expected, radius):
    focus = abs(coords - expected) <= radius
    if not np.any(focus):
        return None
    values = profile - abs(coords - expected) * 0.045
    pos = np.argmax(np.where(focus, values, -1))
    if profile[pos] < 0.48:
        return None
    near = abs(coords - coords[pos]) < 1.5
    return float(np.average(coords[near], weights=profile[near] ** 2))


def _fit(gray, endpoints, axes):
    middle = np.mean(endpoints, axis=0)
    w, h = abs((endpoints[1] - endpoints[0]) @ axes)
    if min(w, h) < 20 or max(w, h) > 320 or max(w, h) > 1.85 * min(w, h):
        return None
    edge = []
    for i, (span, cross) in enumerate(((w, h), (h, w))):
        depth = min(10, 0.09 * span + 3)
        tx = np.arange(-span / 2 - depth, span / 2 + depth, 0.5)
        ty = np.linspace(-cross * 0.36, cross * 0.36, 48)
        field = np.stack(np.meshgrid(tx, ty), axis=-1)
        if i:
            field = field[:, :, ::-1]
        profile = _read(gray, middle + field @ axes.T).mean(axis=0)
        for pos in (-span / 2, span / 2):
            val = _peak(profile, tx, pos, depth)
            if val is None:
                return None
            edge.append(val)
    l, r, t, b = edge
    if min(r - l, b - t) < 20:
        return None
    rect = np.array([[l, t], [r, t], [r, b], [l, b]])
    starts = rect[[0, 1, 2, 3, 0, 1]]
    ends = rect[[1, 2, 3, 0, 2, 3]]
    ts = np.linspace(0.025, 0.975, 84)
    points = starts[:, None, :] + ts[None, :, None] * (ends - starts)[:, None, :]
    ink = _read(gray, middle + points @ axes.T)
    # Verify each edge and each diagonal separately, including the weaker arm.
    if (ink > 0.34).mean(axis=1).min() < 0.91:
        return None
    # A filled column can support all six probes too. Check for whitespace
    # inside the four triangles while tolerating text or a crossing axis.
    center = middle + [(l + r) / 2, (t + b) / 2] @ axes.T
    samples = np.linspace(-0.08, 0.08, 9)
    delta = np.stack(np.meshgrid(samples, samples), axis=-1).reshape(-1, 2)
    triangles = np.array([[0, 0.28], [0, -0.28], [0.28, 0], [-0.28, 0]])
    inside = (triangles[:, None, :] + delta[None, :, :]) * [r - l, b - t]
    blank = (_read(gray, center + inside @ axes.T) < 0.36).mean(axis=1)
    if blank.mean() < 0.60 or (blank > 0.40).sum() < 3:
        return None
    return Frame(
        center,
        axes,
        r - l,
        b - t,
        float(ink.mean()),
    )


def frames(gray, raw):
    axes = basis(plan_angle(raw))
    found = []
    for q in raw:
        if q.get("deleted") or q["type"] != "line" or not 30 <= q["length"] <= 460:
            continue
        f = _fit(gray, np.array([[q["x1"], q["y1"]], [q["x2"], q["y2"]]]), axes)
        if f is None:
            continue
        if np.any(f.center < 0) or np.any(f.center >= gray.shape[::-1]):
            continue
        found.append(f)
    result = []
    for f in sorted(found, key=lambda a: -a.support):
        if all(
            math.dist(f.center, o.center) > 0.25 * min(f.width, f.height)
            for o in result
        ):
            result.append(f)
    return sorted(result, key=lambda f: (round(f.center[1] / 10), f.center[0]))


def counterboxes(gray, frame):
    """Find an adjacent enclosed, empty rectangle at any of the four sides."""
    boxes = {}
    for side in SIDES:
        f = frame.at_side(side)
        w, h = f.width, f.height
        x0, y0 = w * 0.5, -h * 0.6
        view = f.view(gray, (int(1.86 * w), int(3.6 * h)), (x0, y0), 1 / 3)
        cc = cv2.connectedComponentsWithStats(
            (view > 155).astype(np.uint8), connectivity=4
        )[2]
        candidates = []
        for a, b, c, d, n in cc[1:]:
            if (
                a < 3
                or b < 3
                or b + d >= view.shape[0] - 3
                or a + c >= view.shape[1] - 3
            ):
                continue
            if (
                n < 0.84 * c * d
                or a > 0.34 * w * 3
                or not 0.065 * w * 3 < c < 0.58 * w * 3
            ):
                continue
            if (
                c > 1.18 * d
                or not 0.26 * h * 3 < d < 0.94 * h * 3
                or not b < 1.8 * h < b + d
            ):
                continue
            rect = (
                (a - 2.5) / 3 + x0,
                (b - 2.5) / 3 + y0,
                (a + c + 1.5) / 3 + x0,
                (b + d + 1.5) / 3 + y0,
            )
            if abs(rect[1] + rect[3]) > 0.46 * h:
                continue
            candidates.append((a / (3 * w) + abs(d / (3 * h) - 0.6) * 0.14, rect))
        if candidates:
            boxes[side] = tuple(map(float, min(candidates)[1]))
    return boxes


def rectangle(f, box, label):
    a, b, c, d = box
    return chain(f.global_points([(a, b), (a, d), (c, d), (c, b), (a, b)]), label)


def cabin(f, label="elevator"):
    x, y = f.width / 2, f.height / 2
    edges = rectangle(f, (-x, -y, x, y), label)
    cross = f.global_points([(-x, -y), (x, y), (x, -y), (-x, y)])
    return edges + [line(cross[0], cross[1], label), line(cross[2], cross[3], label)]


INTERPRET = """请读建筑工程图。第一张图为全图，第二张每行是一处不同位置的带叉矩形。
左图红框帮助定位，右图是同一矩形及近邻的无标注放大图。方向全部相对于该行右图，
已校正图纸倾斜，上为 top，下为 bottom，左为 left，右为 right。
逐行分析矩形所处空间、相邻构件和开口关系。框中 X 可能是电梯轿厢、板洞、管井或其他构件。
仅当有竖向交通布局及轿厢附属构件的明确证据时才判为电梯。单有 X 不足以判断。
对于电梯，指出轿厢外哪个方向有独立的小矩形配重块，哪个方向有出入口或重叠推拉门扇。
配重在井道内，通常与轿厢平行且中间留有空隙。不要把墙内局部开口误作配重。
不要按常理猜测画面上缺失的部件，看不到的方向填 none。
返回一个 JSON 对象，objects 是逐行的数组，每个对象依次包含
id 行编号，detail 简要空间关系，class 选 lift、void、other 或 unsure，
weight 和 entry 各选 left、right、top、bottom 或 none，confidence 选 high 或 low。
不得给出坐标。附下方全图文字供参考：
"""


def panel(gray, batch, path):
    rows = []
    for j, frame in enumerate(batch):
        size = 448
        s = max(frame.width, frame.height)
        overview = frame.view(gray, (size, size), (-3 * s, -3 * s), 6 * s / size)
        raw = frame.view(gray, (size, size), (-1.18 * s, -1.18 * s), 2.36 * s / size)
        context = cv2.cvtColor(overview, cv2.COLOR_GRAY2BGR)
        x, y = np.rint(
            np.array([frame.width, frame.height]) * size / (12 * s) + 3
        ).astype(int)
        c = size // 2
        cv2.rectangle(context, (c - x, c - y), (c + x, c + y), (38, 49, 218), 1)
        row = cv2.copyMakeBorder(
            np.hstack((context, cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR))),
            28,
            0,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(247, 247, 247),
        )
        cv2.putText(
            row,
            f"R{j + 1}   Context                                       Detail",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        rows.append(row)
    if not rows or not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError("Unable to save the assembly view")


def parse_plan(reply, count, *, allow_partial=False):
    objects = reply.get("objects") if isinstance(reply, dict) else None
    if not isinstance(objects, list) or len(objects) != count:
        return [None] * count
    ids = {f"R{i + 1}": i for i in range(count)}
    plan = [None] * count
    for obj in objects:
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("id"), str)
            or obj["id"] not in ids
        ):
            return [None] * count
        index = ids.pop(obj["id"])
        if obj.get("class") != "lift" or obj.get("confidence") != "high":
            continue
        weight, entry = obj.get("weight"), obj.get("entry")
        if allow_partial and weight == entry and weight in SIDES:
            entry = "none"
        if any(k not in (*SIDES, "none") for k in (weight, entry)) or weight == entry:
            continue
        if not isinstance(obj.get("detail"), str) or not obj["detail"].strip():
            continue
        plan[index] = {"weight": weight, "entry": entry}
    return plan


def _segments(items):
    return np.asarray([[[q["x1"], q["y1"]], [q["x2"], q["y2"]]] for q in items])


def _nearby(prims, points):
    """Claim complete line segments only. Crossing grid lines always survive."""
    x, y = points.min((0, 1)) - 3
    r, b = points.max((0, 1)) + 3
    result = []
    for p in prims:
        if (
            p.get("deleted")
            or p["type"] != "line"
            or p["semantic"]
            not in ("", "annotation", "wall", "glass", "elevator", "opening")
        ):
            continue
        u, v, w, h = p["bbox"]
        if x <= u and y <= v and w <= r and h <= b:
            result.append(p)
    return result


def _aligned(prims, items):
    target = _segments(items)
    candidates = _nearby(prims, target)
    if not candidates:
        return []
    seg = _segments(candidates)
    u = target[:, 1] - target[:, 0]
    ab = seg[:, 1] - seg[:, 0]
    denom = np.maximum((u * u).sum(axis=1), 1e-9)
    direction = (ab @ u.T) ** 2 / (
        np.maximum(1e-9, (ab * ab).sum(axis=1))[:, None] * denom
    )
    points = seg[:, 0, None] + ab[:, None] * np.linspace(0, 1, 13)[None, :, None]
    v = points[:, :, None, :] - target[:, 0]
    fraction = (v * u).sum(axis=-1) / denom
    error = v - np.clip(fraction, 0, 1)[:, :, :, None] * u
    d2 = (error * error).sum(axis=-1)
    lengths = np.linalg.norm(ab, axis=1)
    ok = (direction > 0.88) | (lengths[:, None] < 4)
    residual = np.where(ok[:, None, :], d2, 1e6).min(axis=2)
    # Snapping tolerates endpoint gaps, but never captures parallel wall runs
    # on the far side of the doorway.
    return [
        q["id"]
        for q, err in zip(candidates, residual, strict=True)
        if err.max() <= 2.7**2 and err.mean() <= 1.85**2
    ]


def _match(gray, prims, items, kind):
    if not items:
        return None
    z = _segments(items)
    a, b = np.floor(z.min((0, 1))).astype(int) - 5
    u, v = np.ceil(z.max((0, 1))).astype(int) + 6
    h, w = gray.shape
    if a < 0 or b < 0 or u > w or v > h:
        return None
    box = tuple(map(int, (a, b, u, v)))
    to_remove = _aligned(prims, items)
    # A whole doorway may have been dropped by the coarse vectorizer. Enforce
    # direct raster evidence for every segment, even for an entirely new part.
    source = cv2.dilate(
        (gray[b:v, a:u] < 180).astype(np.uint8), np.ones((3, 3), np.uint8)
    )
    ts = np.linspace(0, 1, 61)
    sample = z[:, 0, None] + (z[:, 1, None] - z[:, 0, None]) * ts[None, :, None]
    pix = np.rint(sample).astype(int) - [a, b]
    coverage = source[pix[:, :, 1], pix[:, :, 0]].mean(axis=1)
    if coverage.min() < 0.95:
        return None
    if to_remove and not local_fidelity(
        gray, box, items, [prims[i] for i in to_remove]
    ):
        return None
    return Proposal(kind, box, remove=to_remove, add=items)


def assemblies(gray, prims, found):
    """Fit all possible parts once. No model response is used for fitting."""
    assemblies = []
    for frame in found:
        car = _match(gray, prims, cabin(frame), "cabin")
        weights = {}
        for side, box in counterboxes(gray, frame).items():
            parts = rectangle(frame.at_side(side), box, "elevator")
            if match := _match(gray, prims, parts, "counterweight"):
                weights[side] = match
        panels = {}
        for side in SIDES:
            oriented = frame.at_side(side)
            parts = [
                p
                for rect in _sliding(oriented, gray)
                for p in rectangle(oriented, rect, "elevator")
            ]
            if match := _match(gray, prims, parts, "sliding_panels"):
                panels[side] = match
        assemblies.append((car, weights, panels))
    return assemblies


def pick(assemblies, plans, policy):
    """Separate confirmation of the entire object from selection of individual parts."""
    chosen = []
    for (car, weights, panels), plan in zip(assemblies, plans, strict=True):
        if not car:
            continue
        if policy == "geometry":
            if not weights:
                continue
            # Prefer a counterweight close to the cabin with sufficient cross
            # section. A thin slot on the wall side is less likely to qualify.
            key = max(weights, key=lambda k: min(q["length"] for q in weights[k].add))
            entry = next((s for s in panels if s != key), None)
        elif policy in ("direct", "labels"):
            if not plan:
                continue
            key, entry = plan["weight"], plan["entry"]
            if key not in weights and entry not in panels:
                continue
        elif policy == "joint":
            if not plan or not weights:
                continue
            key = plan["weight"]
            if key not in weights:
                continue
            entry = plan["entry"]
            if entry == "none" and len(panels) == 1:
                entry = next(iter(panels))
        else:
            raise ValueError("Unknown lift policy")
        items = [car]
        if key in weights:
            items.append(weights[key])
        if entry in panels and entry != key:
            items.append(panels[entry])
        if policy == "labels":
            items = [
                Proposal(p.kind, p.box, labels=dict.fromkeys(p.remove, "elevator"))
                for p in items
                if p.remove
            ]
        chosen.extend(items)
    return chosen


def confirmed(prims, parts):
    """Offline rollout requires corroborating strokes from the original detector.

    Keep the unseeded geometric policy and the model policies separate so a
    recognition error or missing detection can still be measured in isolation.
    Reject any assembly that would collide with another assembly.
    """
    batches = []
    claimed = set()
    for car, weights, panels in parts:
        if not car or sum(prims[i]["semantic"] == "elevator" for i in car.remove) < 2:
            continue
        props = pick([(car, weights, panels)], [None], "geometry")
        ids = [i for p in props for i in p.remove]
        if not ids or len(set(ids)) != len(ids):
            continue
        batches.append((props, set(ids)))
    conflicts = set()
    for _, ids in batches:
        conflicts.update(claimed & ids)
        claimed.update(ids)
    return [p for batch, ids in batches if not ids & conflicts for p in batch]


def _nearest(ink):
    """Location and integrated darkness of the first band on each scan line."""
    dark = ink > 0.36
    starts = dark.argmax(axis=1)
    x = np.arange(ink.shape[1])[None, :]
    stops = np.where((x >= starts[:, None]) & ~dark, x, ink.shape[1]).min(axis=1)
    band = (
        (x >= starts[:, None] - 2)
        & (x < stops[:, None] + 2)
        & dark.any(axis=1)[:, None]
    )
    weights = ink * band
    mass = weights.sum(axis=1)
    center = (weights @ x.reshape(-1)) / np.maximum(1e-8, mass)
    return center, mass


def _runs(mask):
    ids = np.flatnonzero(mask)
    return np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1) if len(ids) else []


def _sliding(f, gray):
    """Resolve broad sliding panels into two outlines when their ink supports it.

    A center split and a pair of overlapping tracks have different density
    profiles. A single wall line or an uninterrupted heavy line supports neither.
    Return pixel measurements, not a guessed standard dimension.
    """
    s = 4
    x0 = f.width / 2 + 2.65
    h = f.height
    view = f.view(
        gray,
        (round(f.width * 0.5 * s), 2 * round(h * 0.68 * s)),
        (x0, -round(h * 0.68 * s) / s),
        1 / s,
    )
    ink = 1.0 - view / 255
    xs, amount = _nearest(ink)
    xs = xs / s + x0
    amount = amount / s
    ys = (np.arange(len(xs)) - len(xs) // 2) / s
    valid = (amount > 1.94) & (amount < 7.5) & (xs < x0 + f.width * 0.36)
    ids = np.where(valid & (abs(ys) < h * 0.315))[0]
    if len(ids) < 0.38 * h * s:
        return []
    valid &= abs(xs - np.median(xs[ids])) < 4.2
    close = cv2.morphologyEx(
        valid[:, None].astype("uint8"), cv2.MORPH_CLOSE, np.ones((s * 3, 1), np.uint8)
    ).ravel()
    spans = [
        z
        for z in _runs(close)
        if ys[z[0]] < 0 < ys[z[-1]] and 0.46 * h * s < len(z) < 1.24 * h * s
    ]
    if not spans:
        return []
    span = spans[0]
    start, end = span[0], span[-1]
    side = round(len(span) * 0.34)
    top = span[s:side]
    bottom = span[-side:-s]
    core = span[side:-side]
    if not len(top) or not len(bottom):
        return []
    a, b = (np.median(xs[z]) for z in (top, bottom))
    wa, wb = (np.median(amount[z]) for z in (top, bottom))
    if not 1.94 < min(wa, wb) <= max(wa, wb) < 3.7:
        return []
    # Shell thickness is the integrated coverage less the nominal pen width.
    half_a, half_b = np.clip((np.array([wa, wb]) - 1.45) * 0.5, 0.33, 1.1)
    if abs(a - b) > 1.55:
        shared = core[
            (amount[core] > 1.38 * max(wa, wb))
            & (abs(xs[core] - (a + b) / 2) < max(1.0, abs(a - b) * 0.43))
        ]
        if len(shared) < s * 1.5:
            return []
        upper_end = ys[shared[-1]]
        lower_start = ys[shared[0]]
    else:
        # A visible gap in a single track indicates two center-opening leaves.
        valley = core[(amount[core] < 0.79 * min(wa, wb)) | (abs(xs[core] - a) > 1.6)]
        if not len(valley) or np.ptp(valley) > s * 3.5:
            return []
        upper_end = ys[valley[0]] - 0.24
        lower_start = ys[valley[-1]] + 0.24
    return [
        (float(a - half_a), float(ys[start]), float(a + half_a), float(upper_end)),
        (float(b - half_b), float(lower_start), float(b + half_b), float(ys[end])),
    ]


def interpret(gray, texts, found, planner, folder: Path):
    if not found:
        return []
    source = folder / "overview.png"
    render_original_with_grid(gray, source, 1300, 920)
    plan = []
    for start in range(0, len(found), 3):
        batch = found[start : start + 3]
        if not planner.remaining:
            plan.extend([None] * len(batch))
            continue
        path = folder / f"assemblies_{start}.png"
        panel(gray, batch, path)
        prompt = INTERPRET + compact(
            {
                "required_ids": [f"R{i + 1}" for i in range(len(batch))],
                "words": drawing_cues(texts)["words"],
            }
        )
        result = planner.ask("identify", prompt, [source, path])
        plan.extend(parse_plan(result, len(batch)))
    return plan
