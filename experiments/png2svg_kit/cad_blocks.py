"""Local CAD reconstruction. Proposals are immutable with respect to the input drawing.
Only validated primitive IDs can be relabeled or retired. Appends keep all prior IDs stable.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
from svg_compiler_v4 import _prim_bbox


@dataclass
class Proposal:
    kind: str
    box: tuple
    add: list[dict] = field(default_factory=list)
    remove: list[int] = field(default_factory=list)
    labels: dict[int, str] = field(default_factory=dict)
    review: bool = False


def describe(props):
    return dict(Counter(p.kind for p in props))


def apply(prims, props):
    stats = Counter()
    touched = set()
    for p in props:
        ids = set(p.remove) | set(p.labels)
        if ids & touched or any(prims[i].get("deleted") for i in ids):
            stats["conflicts"] += 1
            continue
        for i in p.remove:
            prims[i]["deleted"] = True
        for i, label in p.labels.items():
            prims[i]["semantic"] = label
        for a in p.add:
            prims.append(dict(a, id=len(prims), cluster_id="", bbox=_prim_bbox(a)))
        stats[p.kind] += 1
        touched.update(ids)
    return dict(stats)


def line(a, b, s):
    return {
        "type": "line",
        "semantic": s,
        "x1": float(a[0]),
        "y1": float(a[1]),
        "x2": float(b[0]),
        "y2": float(b[1]),
        "length": math.dist(a, b),
    }


def chain(points, s):
    return [line(a, b, s) for a, b in itertools.pairwise(points)]


def arc(center, r, theta, delta, s):
    x, y = map(float, center)
    r, theta, delta = map(float, (r, theta, delta))
    end = theta + delta
    return {
        "type": "arc",
        "semantic": s,
        "cx": x,
        "cy": y,
        "r": r,
        "a0": theta,
        "a1": end,
        "span_deg": abs(math.degrees(delta)),
        "sx": x + r * math.cos(theta),
        "sy": y + r * math.sin(theta),
        "ex": x + r * math.cos(end),
        "ey": y + r * math.sin(end),
        "sweep": int(delta > 0),
        "large": int(abs(delta) > math.pi),
    }


def circle(x, y, r, s):
    return {
        "type": "circle",
        "semantic": s,
        "cx": float(x),
        "cy": float(y),
        "r": float(r),
    }


def within(prims, box, pad=0):
    x, y, r, b = box
    for p in prims:
        u, v, w, h = p["bbox"]
        if (
            not p.get("deleted")
            and u >= x - pad
            and v >= y - pad
            and w <= r + pad
            and h <= b + pad
        ):
            yield p


def supported(g, lines, minimum=0.85):
    # Score all strokes separately. Allow modest registration error, never blank space.
    h, w = g.shape
    for a in lines:
        if a["type"] == "line":
            xs, ys = np.linspace(
                (a["x1"], a["y1"]),
                (a["x2"], a["y2"]),
                min(150, max(6, int(a["length"]))),
            ).T
        else:
            t = np.linspace(a.get("a0", 0), a.get("a1", 2 * math.pi), 12)
            xs, ys = a["cx"] + a["r"] * np.cos(t), a["cy"] + a["r"] * np.sin(t)
        if (
            min(xs) < 0
            or min(ys) < 0
            or max(xs) >= w
            or max(ys) >= h
            or (g[ys.astype(int), xs.astype(int)] < 190).mean() < minimum
        ):
            return False
    return True


def local_boxes(prims, sem="sink", limit=100):
    """Group neighboring predicted sink strokes. Never use labels from a reference."""
    boxes = [p["bbox"] for p in prims if not p.get("deleted") and p["semantic"] == sem]
    while boxes:
        a, b, c, d = boxes.pop()
        while True:
            for i, (x, y, u, v) in enumerate(boxes):
                if x <= c + 4 and y <= d + 4 and u >= a - 4 and v >= b - 4:
                    a, b, c, d = min(a, x), min(b, y), max(c, u), max(d, v)
                    boxes.pop(i)
                    break
            else:
                break
        if 10 <= max(c - a, d - b) <= limit:
            yield (
                max(0, int(a) - 6),
                max(0, int(b) - 6),
                math.ceil(c) + 7,
                math.ceil(d) + 7,
            )


def fit_pair(gray):
    """Recover nested ink contours and reject open strokes and rectangular frames."""
    h, w = gray.shape
    contours, tree = cv2.findContours(
        (gray < 175).astype("uint8"), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )
    ellipses = {}
    for i, cc in enumerate(contours):
        x, y, bw, bh = cv2.boundingRect(cc)
        if min(bw, bh) < 9 or min(x, y, w - x - bw, h - y - bh) < 1 or len(cc) < 16:
            continue
        # A faucet can hide part of the inner rim. Exclude those inward pixels.
        if tree[0, i, 3] >= 0:
            origin, diameters, theta = cv2.fitEllipse(cc)
            if min(diameters) <= 0:
                continue
            co, si = math.cos(math.radians(theta)), math.sin(math.radians(theta))
            radii = np.array(diameters) * 0.5
            radial = np.linalg.norm(
                (cc[:, 0] - origin) @ np.array([[co, -si], [si, co]]) / radii, axis=1
            )
            keep = radial > 0.85
            if keep.mean() < 0.70:
                continue
            cc = cc[keep]
        center, axes, angle = cv2.fitEllipse(cc)
        if axes[0] < 8 or axes[1] > 2 * axes[0]:
            continue
        radians = math.radians(angle)
        co, si = math.cos(radians), math.sin(radians)
        rot = np.array([[co, -si], [si, co]])
        radii = np.array(axes) * 0.5
        rho = np.linalg.norm((cc[:, 0] - center) @ rot / radii, axis=1)
        if np.median(abs(rho - 1)) > 0.075 or np.percentile(abs(rho - 1), 85) > 0.15:
            continue
        ellipses[i] = (np.array(center) + 0.5, radii, rot)
    for i, inner in ellipses.items():
        parent = tree[0, i, 3]
        if parent not in ellipses or tree[0, parent, 3] != -1:
            continue
        outer = ellipses[parent]
        # Two isolated ink rings give four nested contours. Use the center
        # of each stroke instead of pairing both edges of the first ring.
        child = tree[0, i, 2]
        if child in ellipses and np.all(inner[1] > 0.85 * outer[1]):
            hole = tree[0, child, 2]
            if hole in ellipses:
                rim, bowl = ellipses[child], ellipses[hole]
                radius = (outer[1] + inner[1]) * 0.5
                bore = (rim[1] + bowl[1]) * 0.5
                if np.all(
                    (0.48 * radius < bore) & (bore < 0.91 * radius)
                ) and np.linalg.norm(rim[0] - outer[0]) < 0.23 * max(radius):
                    yield (outer[0], radius, outer[2]), (rim[0], bore, rim[2])
                    continue
        ratio = inner[1] / outer[1]
        if np.all((0.48 < ratio) & (ratio < 0.91)) and np.linalg.norm(
            inner[0] - outer[0]
        ) < 0.23 * max(outer[1]):
            yield (
                (outer[0], outer[1] - 0.4, outer[2]),
                (inner[0], inner[1] + 0.4, inner[2]),
            )


def arc_chain(ellipse, offset):
    center, radii, rot = ellipse
    # Piecewise circular approximation. Bound sagitta by 0.2 px on the major axis.
    step = 2 * math.acos(1 - 0.2 / max(radii))
    n = 4 * math.ceil(math.pi / (2 * step))
    t = np.linspace(0, 2 * math.pi, 2 * n + 1)
    pts = (np.column_stack((np.cos(t), np.sin(t))) * radii) @ rot.T + center + offset
    for i in range(n):
        a, m, b = pts[2 * i : 2 * i + 3]
        sides = np.array([m - a, b - a])
        origin = a + np.linalg.solve(2 * sides, np.sum(sides**2, axis=1))
        r = np.linalg.norm(origin - a)
        first = math.atan2(*(a - origin)[::-1])
        yield arc(
            origin,
            r,
            first,
            (math.atan2(*(b - origin)[::-1]) - first) % (2 * math.pi),
            "sink",
        )


def basins(gray, ink, prims):
    # Search near identified sinks first. Use registered instances to recover further
    # occurrences that have no surviving seed strokes, including mirrored fixtures.
    seen = []
    exemplars = []
    boxes = list(local_boxes(prims))
    for repeat in (False, True):
        if repeat:
            boxes = repeat_boxes(gray, exemplars)
        for x, y, u, v in boxes:
            patch = gray[y:v, x:u]
            for outer, inner in fit_pair(patch):
                cx, cy = outer[0] + [x, y]
                if any(math.hypot(cx - a, cy - b) < max(outer[1]) for a, b in seen):
                    continue
                if repeat and any(
                    p["semantic"] not in ("", "wall", "sink")
                    for p in within(prims, (x, y, u, v))
                ):
                    continue
                remove = []
                for p in within(prims, (x, y, u, v), 3):
                    if (
                        p["semantic"]
                        not in (("", "wall", "sink") if repeat else ("sink",))
                        or p["type"] == "circle"
                    ):
                        continue
                    a, b, c, d = (
                        ("x1", "y1", "x2", "y2")
                        if p["type"] == "line"
                        else ("sx", "sy", "ex", "ey")
                    )
                    pts = np.array([[p[a], p[b]], [p[c], p[d]]]) - [x, y]
                    rho = np.linalg.norm((pts - outer[0]) @ outer[2] / outer[1], axis=1)
                    if rho.min() > 0.5 and rho.max() < 1.25:
                        remove.append(p["id"])
                if len(remove) < 3 and not repeat:
                    continue
                arcs = [a for e in (outer, inner) for a in arc_chain(e, (x, y))]
                if not supported(ink, arcs, 0.65):
                    continue
                seen.append((cx, cy))
                if not repeat and len(exemplars) < 4:
                    exemplars.append(patch)
                # An isolated dot inside the bowl is the drain. Keep existing circles.
                n, _, stats, centers = cv2.connectedComponentsWithStats(
                    (patch < 170).astype("uint8")
                )
                for k in range(1, n):
                    _, _, w, h, area = stats[k]
                    dx, dy = centers[k] + 0.5
                    if (
                        2 <= area <= 18
                        and abs(w - h) <= 1
                        and math.hypot(dx + x - cx, dy + y - cy) < min(inner[1]) * 0.7
                    ) and not any(
                        p["type"] == "circle" for p in within(prims, (x, y, u, v))
                    ):
                        arcs.append(
                            circle(
                                dx + x,
                                dy + y,
                                max(0.4, math.sqrt(area / math.pi) - 0.75),
                                "sink",
                            )
                        )
                yield Proposal(
                    "basin_copy" if repeat else "basin", (x, y, u, v), arcs, remove
                )


def repeat_boxes(gray, exemplars):
    # Downsample the search for speed. Shape validation is done at original scale.
    if not exemplars:
        return
    canvas = cv2.pyrDown(gray)
    for source in exemplars:
        for img in (source, source[::-1], source.T):
            a, b = img.shape
            t = cv2.pyrDown(img)
            sim = cv2.matchTemplate(canvas, t, cv2.TM_CCOEFF_NORMED)
            yy, xx = np.where(
                (sim > 0.89) & (sim == cv2.dilate(sim, np.ones((5, 5), np.uint8)))
            )
            for y, x in zip(yy[:60], xx[:60]):
                x, y = int(x) * 2, int(y) * 2
                yield (
                    max(0, x - 2),
                    max(0, y - 2),
                    min(x + b + 2, gray.shape[1]),
                    min(y + a + 2, gray.shape[0]),
                )


def sofa_buttons(gray, prims):
    used = []
    for x, y, u, v in local_boxes(prims, "sofa", 240):
        if min(u - x, v - y) < 30:
            x, u = max(x - 55, 0), u + 55
        patch = gray[y:v, x:u]
        _, _, sizes, centers = cv2.connectedComponentsWithStats(
            (patch < 195).astype("uint8")
        )
        dots = centers[
            (sizes[:, 4] >= 2)
            & (sizes[:, 4] <= 13)
            & (sizes[:, 2] <= 4)
            & (sizes[:, 3] <= 4)
        ] + [x + 0.5, y + 0.5]
        if not 9 <= len(dots) <= 180:
            continue
        # Tuft points form rows and columns. Reject unstructured specks.
        dx, dy = np.abs(dots[:, None] - dots).T
        ok = ((dx < 1.3) & (dy > 3) & (dy < 13)).any(0) & (
            (dy < 1.3) & (dx > 3) & (dx < 13)
        ).any(0)
        if ok.sum() < 8:
            continue
        ok &= np.array(
            [
                not any(math.hypot(dx - p, dy - q) < 2 for p, q in used)
                for dx, dy in dots
            ]
        )
        if ok.sum() < 8:
            continue
        used.extend(dots[ok])
        rem = []
        for p in within(prims, (x, y, u, v)):
            if (
                p["type"] == "line"
                and p["length"] < 4
                and p["semantic"] in ("sofa", "")
            ):
                d = np.linalg.norm(
                    dots[ok] - [(p["x1"] + p["x2"]) / 2, (p["y1"] + p["y2"]) / 2],
                    axis=1,
                )
                if min(d) < 2:
                    rem.append(p["id"])
        strokes = []
        for a, b in dots[ok]:
            strokes.extend(
                [
                    line((a - 1, b), (a + 1, b), "sofa"),
                    line((a, b - 1), (a, b + 1), "sofa"),
                ]
            )
        yield Proposal("tuft", (x, y, u, v), strokes, rem)


def _boxes_overlap(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def propose(gray, prims, meta, texts):
    ink = cv2.erode(gray, np.ones((3, 3), np.uint8))
    classes = {p["semantic"] for p in prims if not p.get("deleted")}
    tmask = meta.get("_tmask")
    props = []
    if meta.get("drawing_type") == "architectural":
        if "sink" in classes:
            props.extend(basins(gray, ink, prims))
        if "sofa" in classes:
            props.extend(sofa_buttons(gray, prims))
        props.extend(furniture(gray, ink, prims, classes, texts))
        from consensus_blocks import propose_consensus_blocks

        handled_boxes = [
            p.box
            for p in props
            if p.kind in ("basin", "basin_copy", "tub", "pan", "mattress", "tank", "urinal", "lounge", "desk", "desk_seat")
        ]
        cons_props = propose_consensus_blocks(
            gray,
            ink,
            prims,
            tmask,
            meta,
            use_ellipse_4arcs=False,
            target_classes={"urinal", "squat_toilet", "sink", "toilet", "chair", "sofa"},
        )
        for cp in cons_props:
            if cp.kind == "consensus_toilet" and any(_boxes_overlap(cp.box, hb) > 0.35 for hb in handled_boxes):
                continue
            props.append(cp)
        if "stairs" in classes:
            from cad_stairs import propose_stairs

            props.extend(propose_stairs(gray, ink, prims, tmask))
        if "single_leaf_door" in classes or "double_leaf_door" in classes:
            from cad_doors import propose_doors

            props.extend(propose_doors(gray, ink, prims, tmask))
    if meta.get("drawing_subtype") == "structural_steel":
        from cad_structure import structural_proposals
        from cad_structural_p2 import propose_structural_p2

        props.extend(structural_proposals(gray, ink, prims, meta, texts))
        prim_by_id = {p["id"]: p for p in prims if not p.get("deleted") and "id" in p}
        extra_caps = []
        for pr in props:
            if pr.kind != "shaft_end":
                continue
            for a in pr.add:
                if a.get("type") == "line" and (a.get("semantic") or "").strip() == "wall":
                    extra_caps.append(a)
            for pid, lsem in pr.labels.items():
                if lsem == "wall" and pid in prim_by_id:
                    extra_caps.append({**prim_by_id[pid], "semantic": "wall"})
        props.extend(propose_structural_p2(gray, ink, prims, extra_caps=extra_caps))
    from cad_circles import propose_circles

    props.extend(propose_circles(gray, ink, prims, tmask))
    return [p for p in props if valid_patch(ink, prims, p)]


def rounded_box(x, y, u, v, r, s):
    return [
        line((x + r, y), (u - r, y), s),
        line((u, y + r), (u, v - r), s),
        line((u - r, v), (x + r, v), s),
        line((x, v - r), (x, y + r), s),
    ] + [
        arc(center, r, i * math.pi / 2, math.pi / 2, s)
        for i, center in enumerate(
            ((u - r, v - r), (x + r, v - r), (x + r, y + r), (u - r, y + r))
        )
    ]


def tub_rims(gray, ink, prims):
    # Opposite straight tangents define the inner rim. The darker end carries the tap.
    sem = "bathtub"
    pool = [p for p in prims if p["semantic"] == sem and not p.get("deleted")]
    for flip in (0, 1):
        bars = []
        for p in pool:
            a, b, c, d = p["bbox"]
            if flip:
                a, b, c, d = b, a, d, c
            if p["type"] == "line" and d - b < 2 and 28 <= c - a <= 140:
                bars.append(((a + c) * 0.5, (b + d) * 0.5, c - a))
        seen = []
        for x, y, w in bars:
            for u, v, l in bars:
                h = v - y
                if not (
                    0.32 * w < h < 0.72 * w
                    and abs(l - w) < 0.2 * w
                    and abs(x - u) < 0.09 * w
                ):
                    continue
                if any(math.hypot(x - a, y - b) < w * 0.55 for a, b in seen):
                    continue
                cx = (x + u) / 2
                r = h * 0.18
                left, right = cx - max(w, l) / 2 - r, cx + max(w, l) / 2 + r

                def pt(a, b, flip=flip):
                    return (b, a) if flip else (a, b)

                def rect(a, b, c, d):
                    return (*pt(a, b), *pt(c, d))

                outer = rect(left - r, y - r, right + r, v + r)
                new = rounded_box(*rect(left, y, right, v), r, sem)
                if not supported(ink, new[:4], 0.55):
                    continue
                for j, corner in enumerate(new[4:], 4):
                    # Some drawings have short gaps between rim tangents and corner arcs.
                    for shift in (0, 1, -1, 2, -2, 3, -3):
                        trial = arc(
                            (
                                corner["cx"] + shift * flip,
                                corner["cy"] + shift * (1 - flip),
                            ),
                            r,
                            corner["a0"],
                            math.pi / 2,
                            sem,
                        )
                        if supported(ink, [trial], 0.83):
                            new[j] = trial
                            break
                if not supported(ink, new, 0.5):
                    continue
                seen.append((x, y))
                cy = (y + v) / 2

                def density(z, r=r, cy=cy):
                    a, b, c, d = map(
                        round, rect(z - r, cy - 1.3 * r, z + r, cy + 1.3 * r)
                    )
                    return int((gray[max(0, b) : d, max(0, a) : c] < 155).sum())

                tap = max((left, right), key=density)
                sign = 1 if tap == right else -1
                side = tap + sign * r * 0.5
                if density(tap) > 1.5 * r * r:
                    for direction in (-1, 1):
                        yy = cy + direction * 0.7 * r
                        spout = rounded_box(
                            *rect(
                                side - 0.8 * r,
                                yy - 0.16 * r,
                                side + 0.5 * r,
                                yy + 0.16 * r,
                            ),
                            0.0,
                            sem,
                        )[:4]
                        if supported(ink, spout, 0.77):
                            new.extend(spout)
                    valve = circle(*pt(tap - sign * 0.68 * r, cy), r * 0.33, sem)
                    if supported(ink, [valve], 0.72):
                        new.append(valve)
                    for a, b in [(y - 0.5 * r, cy - r), (cy + r, v + 0.5 * r)]:
                        edge = line(pt(side, a), pt(side, b), sem)
                        if supported(ink, [edge]):
                            new.append(edge)
                rem = [
                    p["id"]
                    for p in within(pool, outer, 2)
                    if p["type"] != "circle" or any(q["type"] == "circle" for q in new)
                ]
                yield Proposal("tub", outer, new, rem)


def squat_stalls(gray, ink, prims, classes):
    centers = []
    s = "squat_toilet"
    for box in local_boxes(prims, s, 60):
        members = [p for p in within(prims, box) if p["semantic"] == s]
        if len(members) < 3:
            continue
        a, b, c, d = box
        # Use the enclosed rectangular white island to locate a doubled narrow rim.
        patch = gray[b:d, a:c]
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            (patch > 188).astype("uint8"), connectivity=4
        )
        for x, y, w, h, area in stats[1:].tolist():
            if min(x, y, patch.shape[1] - x - w, patch.shape[0] - y - h) < 2:
                continue
            if not (
                5 <= min(w, h) <= 17
                and 1.5 <= max(w, h) / min(w, h) <= 2.9
                and area >= 0.9 * w * h
            ):
                continue
            flip = w > h
            if flip:
                w, h = h, w
            cx, cy = a + x + (h if flip else w) / 2, b + y + (w if flip else h) / 2

            def pt(u, v, cx=cx, cy=cy, flip=flip):
                return (cx + v, cy + u) if flip else (cx + u, cy + v)

            W = w / 2 + 1.0
            H = h / 2 + 1.0
            extra = []
            for sign in [-1, 1]:
                rail = line(pt(sign * (W + 1.25), -H), pt(sign * (W + 1.25), H), s)
                if supported(gray, [rail], 0.65):
                    extra.append(rail)
            if len(extra) < 2:
                continue
            centers.append((cx, cy, flip))
            # The long axis terminates in a small flat lip and two rounded ends.
            for sign in (-1, 1):
                lip = line(
                    pt(-0.82 * W, sign * (H + 1.35)), pt(0.82 * W, sign * (H + 1.35)), s
                )
                if supported(gray, [lip], 0.72):
                    extra.append(lip)
                    for side in (-1, 1):
                        a0 = math.atan2(sign, 0) if not flip else math.atan2(0, sign)
                        delta = (
                            -sign * side * math.pi / 2
                            if not flip
                            else sign * side * math.pi / 2
                        )
                        extra.append(
                            arc(
                                pt(side * (W - 0.5), sign * (H - 0.35)),
                                1.65,
                                a0,
                                delta,
                                s,
                            )
                        )
            yield Proposal("pan", box, extra)
            break
    if "other_plumbing_fixture" not in classes:
        return
    # Repeated banks of cabin partitions and open stall leaves.
    dividers = []
    for x, y, flip in centers:
        if not any(
            25 < math.hypot(x - u, y - v) < 62 and abs((x - u) if flip else (y - v)) < 4
            for u, v, _ in centers
        ):
            continue
        box = (
            (x - 57, y - 29, x + 57, y + 29)
            if flip
            else (x - 29, y - 57, x + 29, y + 57)
        )
        labels = {}
        for p in within(prims, box):
            if p["semantic"] not in ("", "wall", s) or p["type"] != "line":
                continue
            a, b, c, d = p["bbox"]
            along, off = abs((a + c) / 2 - x), abs((b + d) / 2 - y)
            if not flip:
                along, off = off, along
            if (
                18 < along < 49
                and 6 < p["length"] < 35
                or 14 < off < 26
                and p["length"] > 40
            ):
                labels[p["id"]] = "other_plumbing_fixture"
        # Recover short doubled front partitions flanking the narrow door leaf.
        extra = []
        if not flip:
            for p in within(prims, box):
                if p["type"] != "line" or not 19 < p["length"] < 33:
                    continue
                a, b, c, d = p["bbox"]
                if not (7 < c - a < 20 and 15 < d - b < 30 and abs(d - y) < 35):
                    continue
                if abs(x - a) > 20 or abs(d - y) < 18:
                    continue
                pitch = min(
                    (
                        abs(x - u)
                        for u, v, t in centers
                        if not t and abs(y - v) < 4 and 28 < abs(x - u) < 62
                    ),
                    default=0,
                )
                if pitch:
                    for sign in (-1, 1):
                        xx = x + sign * pitch * 0.5
                        if any(abs(xx - u) < 4 and abs(y - v) < 6 for u, v in dividers):
                            continue
                        u, v = round(xx), round(d + 2)
                        if u < 4 or u + 4 >= gray.shape[1] or v < 0:
                            continue
                        # Adjacent cubicles share a thin double partition, often
                        # fused into a long wall by the skeleton.
                        patch = gray[v : round(y + 0.57 * pitch), u - 3 : u + 4]
                        if len(patch) < pitch:
                            continue
                        profile = 1 - np.median(patch, axis=0) / 255
                        if not 1.9 < profile.sum() < 3.8:
                            continue
                        center = float(
                            u + np.average(np.arange(-3, 4) + 0.5, weights=profile)
                        )
                        for off in (-0.58, 0.58):
                            part = line(
                                (center + off, d + 1.4),
                                (center + off, y + 0.62 * pitch),
                                "other_plumbing_fixture",
                            )
                            if supported(gray, [part], 0.87) and not any(
                                q["type"] == "line"
                                and abs(q["bbox"][0] - center - off) < 0.75
                                and q["length"] > pitch
                                for q in within(prims, box)
                            ):
                                extra.append(part)
                        dividers.append((xx, y))
                dx = x - a
                if not 8 < dx < 19:
                    continue
                for sign in (-1, 1):
                    start = x + sign * dx
                    for length in (1.55 * dx, 0.48 * dx):
                        part = chain(
                            [
                                (start + sign * length, d + 1.6),
                                (start, d + 1.6),
                                (start, d + 0.35),
                                (start + sign * length, d + 0.35),
                            ],
                            "other_plumbing_fixture",
                        )
                        if supported(gray, part, 0.7):
                            extra.extend(part)
                            break
                break
        if labels or extra:
            yield Proposal("stall", box, extra, labels=labels)


def reception(prims, texts):
    # A counter has a worktop much deeper than a wall. Demand the parallel front and back edges.
    for t in texts:
        if not any(kw in t["text"] for kw in ("服务台", "前台", "接待台")):
            continue
        x, y = t["cx"], t["cy"]
        box = x - 230, y - 165, x + 230, y + 165
        pool = [p for p in within(prims, box) if p["semantic"] in ("", "wall", "table")]
        labels = {}
        for i in (0, 1):
            bars = []
            for p in pool:
                if p["type"] != "line":
                    continue
                a, b, c, d = p["bbox"]
                if i:
                    a, b, c, d = b, a, d, c
                if d - b < 2.5 and c - a >= 65 and a - 25 < (y if i else x) < c + 25:
                    bars.append((a, c, (b + d) / 2, p))
            for a, b, z, p in bars:
                for c, d, v, q in bars:
                    if not 15 <= v - z <= 36 or min(d, b) - max(c, a) < 0.72 * max(
                        d - c, b - a
                    ):
                        continue
                    if min(abs(z - (x if i else y)), abs(v - (x if i else y))) > 120:
                        continue
                    for r in (p, q):
                        if r["semantic"] != "table":
                            labels[r["id"]] = "table"
        if labels:
            yield Proposal("reception", box, labels=labels, review=True)


def room_furniture(gray, ink, prims, stats):
    # Find circular coffee tables flanked by matching armchairs.
    chairs = [p for p in prims if not p.get("deleted") and p["semantic"] == "chair"]
    beds = [p for p in prims if not p.get("deleted") and p["semantic"] == "bed"]
    for p in prims:
        if (
            p.get("deleted")
            or p["type"] != "circle"
            or p["semantic"] not in ("", "annotation")
        ):
            continue
        x, y, r = p["cx"], p["cy"], p["r"]
        if not 9 < r < 55:
            continue
        box = (x - 3 * r, y - 1.15 * r, x + 3 * r, y + 1.15 * r)
        group = [
            p
            for p in within(chairs, box)
            if p["bbox"][2] < x - r * 0.7 or p["bbox"][0] > x + r * 0.7
        ]
        if (
            sum(q["bbox"][2] < x for q in group) < 2
            or sum(q["bbox"][0] > x for q in group) < 2
        ):
            continue
        labels = {p["id"]: "table"}
        add = []
        rem = []
        for sign in (-1, 1):
            side = [q for q in group if (q["bbox"][0] - x) * sign > 0]
            xs = [v for q in side for v in (q["bbox"][0], q["bbox"][2])]
            if not xs:
                continue
            mx = (min(xs) + max(xs)) / 2

            # Fit the flat seat chord to ink; the back and armrests form two concentric arcs.
            def fit_seat(mx, r=r, y=y):
                for dy in (-0.7 * r, 0.7 * r):
                    if supported(
                        gray,
                        [
                            line(
                                (mx - 0.44 * r, y + dy),
                                (mx + 0.44 * r, y + dy),
                                "chair",
                            )
                        ],
                        0.68,
                    ):
                        return math.copysign(1, dy)
                return 0

            facing = fit_seat(mx)
            if not facing:
                continue
            pivot = y + facing * r * 0.08
            parts = [
                line(
                    (mx - 0.5 * r, pivot + 0.6 * r * facing),
                    (mx + 0.5 * r, pivot + 0.6 * r * facing),
                    "chair",
                )
            ]
            for f in (0.5, 0.68):
                parts.append(arc((mx, pivot), f * r, 0, -math.pi * facing, "chair"))
                for k in (-1, 1):
                    parts.append(
                        line(
                            (mx + k * f * r, pivot),
                            (
                                mx + k * f * r,
                                pivot + (0.6 if f == 0.5 else 0.44) * r * facing,
                            ),
                            "chair",
                        )
                    )
            if supported(ink, parts, 0.52):
                rem.extend(q["id"] for q in side)
                add.extend(parts)
        yield Proposal("lounge", box, add, rem, labels, True)
    # A wall desk consists of adjacent compartments along a common panel.
    for x, y, w, h, a in stats:
        if not (15 < w < 55 and 1.15 * w < h < 2.5 * w and 0.26 < a / (w * h) < 0.65):
            continue
        box = x - 4, y - 4, x + w + 4, y + h + 4
        if not any(
            abs((p["bbox"][0] + p["bbox"][2]) / 2 - x) < 6 * w
            and abs(p["bbox"][1] - y) < 3 * h
            for p in beds
        ):
            continue
        if len(list(within(prims, box))) < 4:
            continue
        for direction in (-1, 1):
            ty = y + h if direction == 1 else y
            other = [
                (u, v, c, d)
                for u, v, c, d, _ in stats
                if abs(u - x) < 2
                and abs(c - w) < 2
                and abs((v if direction == 1 else v + d) - ty) < 5
                and 1.5 * w < d < 2.7 * w
            ]
            if not other:
                continue
            _, v, _, d = other[0]
            full = x - 16, min(y, v) - 2 * w, x + w + 16, max(y + h, v + d) + 2 * w
            labels = {}
            for p in within(prims, full, 3):
                if p["type"] != "line" or p["semantic"] not in ("", "wall", "bed"):
                    continue
                l, t, r, b = p["bbox"]
                if (
                    abs(l - x) < 3
                    and abs(r - x - w) < 3
                    or abs(l - x - w) < 3
                    and b - t >= w * 3
                ):
                    labels[p["id"]] = "table"
                elif p["semantic"] == "bed" and t >= y - 3 and b <= y + h + 3:
                    labels[p["id"]] = ""
                elif t >= v + 2 and b <= v + d - 2 and 2 < p["length"] < w:
                    labels[p["id"]] = "chair"
            seat = office_chair(gray, ink, prims, stats, x, v, w, d)
            if seat:
                for key in seat.remove:
                    labels.pop(key, None)
                yield seat
            if labels:
                yield Proposal("desk", full, labels=labels, review=True)
            break


def furniture(gray, ink, prims, classes, texts):
    if "bathtub" in classes:
        tubs = list(tub_rims(gray, ink, prims))
        yield from tubs
        if "other_plumbing_fixture" in classes:
            yield from bath_partitions(prims, tubs)
    if "squat_toilet" in classes:
        yield from squat_stalls(gray, ink, prims, classes)
    if "table" in classes or "sofa" in classes:
        yield from reception(prims, texts)
    if {"bed", "chair"} <= classes:
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            (gray > 188).astype("uint8"), connectivity=4
        )
        beds = list(mattress_corners(ink, prims, stats[1:].tolist()))
        yield from beds
        yield from bedside(prims, beds)
        if "toilet" in classes:
            yield from cisterns(ink, prims, stats[1:].tolist())
        if "squat_toilet" in classes:
            yield from bowl_rows(gray, ink, prims)
        yield from room_furniture(gray, ink, prims, stats[1:].tolist())
        from cad_structure import bends

        for p in bends(gray, ink, prims):
            x, y, u, v = p.box
            if min(u - x, v - y) > 40:
                p.review = True
                yield p


def cisterns(ink, prims, stats):
    # Identify the narrow, rounded, white tank next to a wider bowl.
    s = "toilet"
    pool = [p for p in prims if not p.get("deleted") and p["semantic"] == s]
    for x, y, w, h, a in stats:
        if not (4 <= w <= 16 and 2.1 * w <= h <= 3.5 * w and a > 0.92 * w * h):
            continue
        for sign in (-1, 1):
            edge = x - 1 if sign < 0 else x + w + 1
            left, right = sorted((edge, edge + sign * h * 1.38))
            box = left - 2, y - 4, right + 2, y + h + 4
            bowl = list(within(pool, box))
            if len(bowl) < 2 or not any(p["type"] == "arc" for p in bowl):
                continue
            walls = rounded_box(x - 1, y - 1, x + w + 1, y + h + 1, 0.15 * (w + 2), s)
            parts = walls[4:]
            for p in walls[:4]:
                if not any(
                    math.dist(q["bbox"][:2], _prim_bbox(p)[:2]) < 3
                    and math.dist(q["bbox"][2:], _prim_bbox(p)[2:]) < 5
                    for q in bowl
                ):
                    parts.append(p)
            if not supported(ink, parts, 0.8):
                continue
            remove = [
                p["id"]
                for p in bowl
                if p["type"] == "arc" and p["r"] < 5 and abs(p["cx"] - edge) < 4
            ]
            yield Proposal(
                "tank", (left - w, y - 4, right + w, y + h + 4), parts, remove
            )
            break


def mattress_corners(ink, prims, stats):
    # An unobstructed sheet and a pillow are adjacent white islands. Recover the
    # bed end from the two tangent corners instead of a single long bowed edge.
    beds = [p for p in prims if not p.get("deleted") and p["semantic"] == "bed"]
    for x, y, w, h, a in stats:
        if not (24 < h < 85 and 1.25 * h < w < 1.72 * h and a > 0.93 * w * h):
            continue
        for sign in (1, -1):
            edge = x - 1 if sign == 1 else x + w + 1
            u = edge + sign * h * 2.35
            box = min(edge, u) - 2, y - 3, max(edge, u) + 2, y + h + 3
            group = list(within(beds, box))
            if len(group) < 5 or not any(q.get("length", 0) > w for q in group):
                continue
            r = h * 0.09
            top, bot = y - 1, y + h + 1
            extra = [line((edge, top + r), (edge, bot - r), "bed")]
            for z, k in [(top, 1), (bot, -1)]:
                extra.append(
                    arc(
                        (edge + sign * r, z + k * r),
                        r,
                        -k * math.pi / 2,
                        -k * sign * math.pi / 2,
                        "bed",
                    )
                )
            if not supported(ink, extra, 0.75):
                continue
            rem = [
                p["id"]
                for p in group
                if abs((p["bbox"][0] + p["bbox"][2]) / 2 - edge) < 0.18 * h
            ]
            # Headboard pair and pillow seam at a fixed offset from the foot.
            for offset, dy in [(2.2, 0), (2.27, 0), (1.75, 0.11)]:
                a = edge + sign * h * offset
                rail = line((a, top + h * dy), (a, bot - h * dy), "bed")
                if supported(ink, [rail], 0.9) and not any(
                    q["type"] == "line"
                    and abs(q["x1"] - a) < 1.4
                    and abs(q["x2"] - a) < 1.4
                    for q in group
                ):
                    extra.append(rail)
            yield Proposal("mattress", box, extra, rem)
            break


def bowl_rows(gray, ink, prims):
    # Match a bank of wall-mounted, valve-topped bowls. Only admit a repeated
    # pattern with independent wall contact and symmetric sides.
    s = "urinal"
    pool = [p for p in prims if p["semantic"] in (s, "") and not p.get("deleted")]
    anchors = [p["bbox"][:2] for p in prims if p["semantic"] in (s, "squat_toilet")]
    for flip in (False, True):
        g = gray.T if flip else gray
        # Small disconnected dark valve near a horizontal attachment edge.
        bw = (g < 165).astype("uint8")
        bars = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, 12), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(bw - bars)
        seeds = []
        for k in np.flatnonzero((stats[:, 4] >= 3) & (stats[:, 4] <= 13)):
            x, y = centers[k] + 0.5
            if min(x, y, g.shape[1] - x, g.shape[0] - y) < 22:
                continue
            if not any(
                abs(q[int(flip)] - x) < 180 and abs(q[1 - flip] - y) < 155
                for q in anchors
            ):
                continue
            for sign in (1, -1):

                def pt(a, b, y=y, sign=sign, flip=flip, x=x):
                    return (y + sign * b, x + a) if flip else (x + a, y + sign * b)

                shapes = chain([pt(-9, 6), pt(-9, -3), pt(9, -3), pt(9, 6)], s)
                if not supported(ink, shapes, 0.88):
                    continue
                # Tangent arc through three points in global coordinates.
                for side in (-1, 1):
                    for offset in (0, 1.5):
                        shapes.append(
                            three_points(
                                pt(9 * side, 6),
                                pt((4.5 + offset) * side, 9),
                                pt(0, 14),
                                s,
                            )
                        )
                shapes.extend(
                    [
                        three_points(pt(-9, 6), pt(0, 3), pt(9, 6), s),
                        circle(*pt(0, 0), 1, s),
                    ]
                )
                if not supported(ink, shapes, 0.65):
                    continue
                seeds.append((x, y, sign, shapes))
                break
        for x, y, sign, parts in seeds:
            if not any(
                24 < abs(x - u) < 55 and abs(y - v) < 3 and d == sign
                for u, v, d, _ in seeds
            ):
                continue
            box = x - 13, y - 17, x + 13, y + 17
            if flip:
                box = (box[1], box[0], box[3], box[2])
            rem = [q["id"] for q in within(pool, box)]
            if rem:
                yield Proposal("urinal", box, parts, rem, review=True)


def three_points(a, b, c, s):
    u = np.asarray(a)
    sides = np.array([b, c]) - u
    center = u + np.linalg.solve(2 * sides, np.sum(sides**2, axis=1))
    theta = math.atan2(*(u - center)[::-1])
    delta = (math.atan2(*(np.asarray(c) - center)[::-1]) - theta + math.pi) % (
        2 * math.pi
    ) - math.pi
    return arc(center, math.dist(center, a), theta, delta, s)


def bath_partitions(prims, tubs):
    """The front edge of a built-in tub and the ledge opposite it form a repeated wet area."""
    for tub in tubs:
        a, b, c, d = tub.box
        h = d - b
        if not 1.65 * h < c - a < 2.35 * h:
            continue
        for sign in (-1, 1):
            y = d - 0.06 * h if sign == 1 else b + 0.06 * h
            y2 = y + sign * 1.7 * h
            box = (a - 0.65 * h, min(y, y2) - 6, c + 0.65 * h, max(y, y2) + 6)
            bars = [
                p
                for p in within(prims, box)
                if p["type"] == "line"
                and p["bbox"][3] - p["bbox"][1] < 2
                and p["semantic"] in ("", "wall", "bathtub")
            ]
            front = [
                p
                for p in bars
                if abs(p["bbox"][1] - y) < 0.10 * h and 2.3 * h < p["length"] < 3.1 * h
            ]
            back = [
                p
                for p in bars
                if abs(p["bbox"][1] - y2) < 0.12 * h
                and 1.45 * h < p["length"] < 1.8 * h
            ]
            if front and back:
                yield Proposal(
                    "bath_partition",
                    box,
                    labels={p["id"]: "other_plumbing_fixture" for p in front + back},
                    review=True,
                )


def bedside(prims, beds):
    for i, p in enumerate(beds):
        x, y, r, b = p.box
        for q in beds[i + 1 :]:
            u, v, _w, _d = q.box
            if abs(x - u) > 4 or not 0.22 * (b - y) < v - b < 0.60 * (b - y):
                continue
            box = x, b - 1, r, v + 1
            labels = {
                t["id"]: ""
                for t in within(prims, box, 2)
                if t["semantic"] == "bed" and t.get("length", 0) < v - b
            }
            if len(labels) >= 4:
                yield Proposal("bedside", box, labels=labels, review=True)


def office_chair(gray, ink, prims, stats, x, y, w, h):
    """A ribbed chair seen partly under a writing desk. The desk splits the seat in two."""
    cells = [
        (u, v, a, b)
        for u, v, a, b, size in stats
        if x - w < u < x + 2 * w
        and y < v < y + h
        and size > 0.8 * a * b
        and 0.45 * w < b < 0.85 * w
    ]
    for u, v, a, b in cells:
        if not 0.32 * w < a < 0.5 * w:
            continue
        for l, t, c, d in cells:
            if not (
                0.12 * w < c < 0.26 * w
                and abs(t + d * 0.5 - v - b * 0.5) < 2
                and 1 <= b - d < 4
            ):
                continue
            if not (1 <= max(u, l) - min(u + a, l + c) <= 3):
                continue
            sign = 1 if l > u else -1
            cy = v + b * 0.5
            front = u - 1 if sign == 1 else u + a + 1
            back = l + c + 1 if sign == 1 else l - 1
            half = b * 0.5 + 1

            def pt(r, z, back=back, sign=sign, half=half, cy=cy):
                return (back + sign * r * half, cy + z * half)

            s = "chair"
            parts = chain(
                [
                    pt(0, -0.86),
                    (front, cy - half),
                    (front, cy + half),
                    pt(0, 0.86),
                    pt(0, -0.86),
                ],
                s,
            )
            parts += chain(
                [
                    pt(0, -0.86),
                    pt(0.25, -1),
                    pt(0.41, -1),
                    pt(0.41, 1),
                    pt(0.25, 1),
                    pt(0, 0.86),
                ],
                s,
            )
            parts.append(line(pt(0.25, -1), pt(0.25, 1), s))
            if not supported(ink, parts, 0.8):
                continue
            # Only draw paired rib edges inside a solid dark backrest.
            for z in (-0.72, -0.28, 0.28, 0.72):
                rib = [line(pt(0, z + k), pt(0.25, z + k), s) for k in (-0.06, 0.06)]
                if supported(gray, rib, 0.62):
                    parts.extend(rib)
            edge = back + 0.41 * half * sign
            box = (
                min(edge, front) - 2,
                cy - half - 2,
                max(edge, front) + 2,
                cy + half + 2,
            )
            rem = [
                q["id"]
                for q in within(prims, box)
                if q["semantic"] in ("", "chair", "wall", "bed")
            ]
            return Proposal("desk_seat", box, parts, rem)


def valid_patch(ink, prims, proposal):
    """Protect grid/text and check both ink support and coverage of replaced strokes."""
    ids = set(proposal.remove) | set(proposal.labels)
    if any(
        i < 0
        or i >= len(prims)
        or prims[i]["id"] != i
        or prims[i].get("deleted")
        or prims[i]["semantic"] in ("grid", "text")
        for i in ids
    ):
        return False
    if not proposal.add:
        return not proposal.remove
    if not supported(ink, proposal.add, 0.45):
        return False
    if not proposal.remove:
        return True
    from svg_compiler_v4 import draw_prim

    boxes = [prims[i]["bbox"] for i in proposal.remove]
    x, y = np.floor(np.min(boxes, axis=0)[:2]).astype(int) - 6
    r, b = np.ceil(np.max(boxes, axis=0)[2:]).astype(int) + 7
    old = np.zeros((b - y, r - x), np.uint8)
    new = np.zeros_like(old)
    for i in proposal.remove:
        draw_prim(old, prims[i], x, y, 1, 255, 1)
    for a in proposal.add:
        draw_prim(new, a, x, y, 1, 255, 1)
    hits = cv2.dilate(new, np.ones((9, 9), np.uint8))[old > 100]
    return bool(len(hits) and (hits > 40).mean() >= 0.8)
