"""Beam-grid junctions, local reinforcement classification and opening frames."""

import itertools
import math
from functools import lru_cache  # noqa: F401 - kept for backward compatibility

import cv2
import numpy as np
from cad_blocks import Proposal, chain, line, supported, within


def score_analytical_hanger(local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure training-free analytical geometric U-hanger verification on 13x19 normalized ink patches.

    A flared U-hanger transitions inward from outer shoulders (r=3..4, c=2..4 & c=14..16),
    through sloped diagonal legs (r=5..8), to a flat bottom bar (r=9..10, c=6..12),
    leaving upper-inner pockets (r=4, c=6..7 & c=11..12) and outer pockets light.
    """
    top_beams = np.minimum(
        local[:, 1:5, :4].mean(axis=(1, 2)),
        local[:, 1:5, -4:].mean(axis=(1, 2)),
    )
    sh_l = local[:, 3:5, 2:5].max(axis=(1, 2))
    sh_r = local[:, 3:5, 14:17].max(axis=(1, 2))
    bot = local[:, 9:11, 6:13].max(axis=1).mean(axis=1)
    leg_l = local[:, 5:8, 3:7].max(axis=2).mean(axis=1)
    leg_r = local[:, 5:8, 12:16].max(axis=2).mean(axis=1)
    up_out_l = local[:, 0:2, 2:5].mean(axis=(1, 2))
    up_out_r = local[:, 0:2, 14:17].mean(axis=(1, 2))
    slope_l = (local[:, 5, 3:5].max(axis=1) - local[:, 8, 2:4].max(axis=1)) + (
        local[:, 8, 5:7].max(axis=1) - local[:, 5, 6:8].max(axis=1)
    )
    slope_r = (local[:, 5, 14:16].max(axis=1) - local[:, 8, 15:17].max(axis=1)) + (
        local[:, 8, 12:14].max(axis=1) - local[:, 5, 11:13].max(axis=1)
    )
    in_gap = np.maximum(
        local[:, 4, 6:8].mean(axis=1), local[:, 4, 11:13].mean(axis=1)
    )
    col_corners = np.mean(local[:, [4, 8]][:, :, [1, 2, 16, 17]], axis=(1, 2))
    ok = (
        (top_beams >= 0.19)
        & (sh_l >= 0.58)
        & (sh_r >= 0.58)
        & (np.minimum(leg_l, leg_r) >= 0.60)
        & (bot >= 0.65)
        & (col_corners <= 0.32)
        & (slope_l >= 0.35)
        & (slope_r >= 0.35)
        & (in_gap <= 0.35)
        & (np.maximum(up_out_l, up_out_r) <= 0.35)
    )
    score = (
        0.25 * (slope_l + slope_r)
        + 0.20 * (sh_l + sh_r)
        + 0.20 * bot
        - 0.30 * in_gap
    )
    return ok, score


def hook_sites(gray):
    for transpose, g in enumerate((gray, gray.T)):
        # Scan only pairs of horizontal tracks with a visible centerline crossing.
        black = (g < 165).astype(np.uint8)
        track = cv2.boxFilter(black, cv2.CV_16U, (19, 1), normalize=False) >= 14
        peaks = np.zeros_like(track)
        for lo, hi in [(3, 3), (3, 4), (4, 3), (4, 4), (5, 5), (4, 5)]:
            peaks[lo:-hi] |= track[: -lo - hi] & track[lo + hi :]
        peaks[:7] = peaks[-7:] = False
        peaks[:, :10] = peaks[:, -10:] = False
        y, x = np.where(
            peaks & (cv2.boxFilter(black, cv2.CV_16U, (1, 9), normalize=False) >= 7)
        )
        if not len(x):
            continue
        windows = np.lib.stride_tricks.sliding_window_view(g, (13, 19))
        for start in range(0, len(x), 10000):
            yy, xx = y[start : start + 10000], x[start : start + 10000]
            patches = 1.0 - windows[yy - 6, xx - 9].astype(np.float32) / 255
            for side in (1, -1):
                local = patches[:, ::side]
                ok, sc = score_analytical_hanger(local)
                for j in np.where(ok)[0]:
                    cx, cy = int(xx[j]) + 0.5, int(yy[j]) + 0.5
                    yield (
                        float(sc[j]),
                        cy if transpose else cx,
                        cx if transpose else cy,
                        transpose,
                        side,
                    )


def hooks(gray, ink, prims):
    used = []
    for score, x, y, flip, side in sorted(hook_sites(gray), reverse=True):
        if any(math.hypot(x - u, y - v) < 10 for u, v in used):
            continue
        box = x - 10, y - 10, x + 10, y + 10
        pts = [
            (-7.5, -2.5),
            (-5.5, -2.5),
            (-3.5, 3.5),
            (3.5, 3.5),
            (5.5, -2.5),
            (7.5, -2.5),
        ]
        shaped = [
            (x + b * side, y + a) if flip else (x + a, y + b * side) for a, b in pts
        ]
        new = chain(shaped, "rebar")
        if not supported(ink, new, 0.85):
            continue
        rem = [
            p["id"]
            for p in within(prims, box)
            if p["semantic"] in ("rebar", "", "opening")
            and p["type"] == "line"
            and p["length"] < 12
        ]
        used.append((x, y))
        yield Proposal("hanger", box, new, rem)


def structural_proposals(gray, ink, prims, meta, texts):
    counts = meta.get("keyword_counts", {})
    reinforced = (
        counts.get("beam_rebar_strict", 0) >= 15
        and 4 <= meta.get("dominant_thickness_px", 0) <= 12
    )
    if reinforced:
        yield from hooks(gray, ink, prims)
        if meta.get("envelope"):
            yield from curved_voids(gray, ink, prims, meta)
    elif counts.get("steel_codes", 0) > 10:
        yield from tie_ends(gray, ink, prims)
    if not all(
        meta.get(k) for k in ("grid_xs", "grid_ys", "dominant_thickness_px", "envelope")
    ):
        return
    yield from frame_ends(prims, meta, texts)
    yield from bends(gray, ink, prims)
    yield from tracks(gray, prims, meta)
    if reinforced:
        yield from grid_intervals(gray, prims, meta)
        yield from steel_lattice(prims, meta)
        yield from square_columns(gray, prims, meta)


def axis(p):
    x, y, r, b = p["bbox"]
    if p["type"] != "line":
        return None
    if b - y < min(3.0, 0.12 * (r - x) + 0.3):
        return 0
    if r - x < min(3.0, 0.12 * (b - y) + 0.3):
        return 1
    return None


def frame_ends(prims, meta, texts):
    # Stair callouts are independent evidence of wall panels around stair openings.
    # Look for beam-width end caps along a grid, away from actual column nodes.
    width = meta["dominant_thickness_px"]
    import re

    stairs = [
        (t["cx"], t["cy"])
        for t in texts
        if not t.get("deleted") and re.search(r"楼梯|LT\d", t["text"], re.IGNORECASE)
    ]
    if not stairs:
        return
    xs, ys = meta["grid_xs"], meta["grid_ys"]
    if not xs or not ys:
        return
    for p in prims:
        if (
            p.get("deleted")
            or p["semantic"] not in ("", "concrete_beam", "steel_beam", "opening")
            or axis(p) is None
        ):
            continue
        if not 0.53 * width <= p["length"] <= 1.22 * width:
            continue
        a, b, c, d = p["bbox"]
        x, y = (a + c) / 2, (b + d) / 2
        dist = min(math.hypot(x - u, y - v) for u, v in stairs)
        if dist > 13 * width:
            continue
        along, cross = min(abs(x - u) for u in xs), min(abs(y - v) for v in ys)
        if axis(p):
            along, cross = cross, along
        if along > 0.67 * width or cross < 1.05 * width:
            continue
        yield Proposal(
            "shaft_end",
            (x - 55, y - 55, x + 55, y + 55),
            labels={p["id"]: "wall"},
            review=True,
        )


def bends(gray, ink, prims):
    # In a rectangular slab void the slash follows a steep leg then a shallow one.
    # The lower-right white region survives even when the short leg vanishes in a skeleton.
    cc = cv2.findContours(
        (gray > 175).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    seen = []
    for c in cc:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 7 or max(w, h) > 260 or max(w, h) > 7 * min(w, h):
            continue
        fill = cv2.contourArea(c) / ((w - 1) * (h - 1))
        if not 0.50 <= fill < 0.96:
            continue
        poly = cv2.approxPolyDP(c, max(1, 0.018 * max(w, h)), True).reshape(-1, 2) - [
            x,
            y,
        ]
        if not 3 <= len(poly) <= 7:
            continue
        pts = poly / [w - 1, h - 1]
        if not all(
            np.min(np.linalg.norm(pts - a, axis=1)) < 0.18
            for a in [(1, 1), (0, 1), (1, 0)]
        ):
            continue
        k = np.argmin(pts.sum(1))
        fx, fy = pts[k]
        if fx + fy > 0.82 or fx + fy < 0.13 or max(fx, fy) > 0.63:
            continue
        # Locate the two frame edges at the ends of the slash.
        left, top = x - 1, y - 1
        right, bot = x + w + 1, y + h + 1
        if x < 6 or y < 6 or right + 3 >= gray.shape[1] or bot + 3 >= gray.shape[0]:
            continue
        a = (gray[y : y + h, x - 5 : x] < 165).mean(0)
        b = (gray[y - 5 : y, x : x + w] < 165).mean(1)
        if min(max(a), max(b)) < 0.7:
            continue
        left = x - 4.5 + int(a.argmax())
        top = y - 4.5 + int(b.argmax())
        box = (left, top, right, bot)
        if any(abs(left - u) + abs(top - v) < 6 for u, v in seen):
            continue
        corner = (float(x + poly[k, 0] - 0.5), float(y + poly[k, 1] - 0.5))
        diag = chain([(left, bot), corner, (right, top)], "opening")
        border = chain(
            [(left, top), (right, top), (right, bot), (left, bot), (left, top)],
            "opening",
        )
        if not supported(ink, border, 0.87) or not supported(ink, diag, 0.9):
            continue
        if not supported(gray, diag, 0.42):
            continue
        # Avoid overwriting beams and grids. Reuse existing side strokes.
        rem = []
        labels = {}
        add = diag[:]
        sides = [False] * 4
        for p in within(prims, box, 3):
            if p["type"] != "line" or p["semantic"] not in (
                "",
                "opening",
                "steel_beam",
                "concrete_beam",
                "rebar",
            ):
                continue
            m, n, r, s = p["bbox"]
            if axis(p) is None or (
                m > left + 2 and n > top + 2 and r < right - 2 and s < bot - 2
            ):
                if (p["x2"] - p["x1"]) * (p["y2"] - p["y1"]) <= 0 and p["semantic"] in (
                    "",
                    "opening",
                    "rebar",
                ):
                    rem.append(p["id"])
                continue
            for j, d in enumerate(
                (abs(n - top), abs(r - right), abs(s - bot), abs(m - left))
            ):
                if d < 2.5 and axis(p) == j % 2:
                    sides[j] = True
                    if p["semantic"] != "opening":
                        labels[p["id"]] = "opening"
                    break
        if min(w, h) < 40:
            for j, side in enumerate(border):
                if sides[j]:
                    continue
                # Add a frame edge only when there is no through-line on that rail.
                i = j % 2
                a, b = (side["x1"], side["x2"]) if i == 0 else (side["y1"], side["y2"])
                mid = (a + b) / 2
                q = side["x1"] if i else side["y1"]
                if not any(
                    not p.get("deleted")
                    and p["bbox"][i] <= mid <= p["bbox"][i + 2]
                    and abs(p["bbox"][1 - i] - q) < 2
                    and axis(p) == i
                    for p in prims
                ):
                    add.append(side)
        seen.append((left, top))
        yield Proposal("slot", box, add, rem, labels)


def tracks(gray, prims, meta):
    # Recover long, thin axis-aligned members from grayscale, independently of
    # skeleton tracing. A white gap through the track splits adjacent spans.
    x0, y0, x1, y1 = meta["envelope"]
    for i, g in enumerate((gray, gray.T)):
        rails = []
        for p in prims:
            if p.get("deleted") or axis(p) != i:
                continue
            box = p["bbox"]
            rails.append((box[i], box[i + 2], (box[1 - i] + box[3 - i]) * 0.5, p))
        min_run = 44
        mask = cv2.morphologyEx(
            (g < 155).astype("uint8"),
            cv2.MORPH_OPEN,
            np.ones((1, min_run + 1), np.uint8),
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, _ in stats[1:]:
            if h > 3 or w < min_run:
                continue
            lo, hi, z = float(x), float(x + w), float(y + h / 2)
            box = (lo, z, hi, z) if not i else (z, lo, z, hi)
            if not (x0 <= box[0] and y0 <= box[1] and x1 >= box[2] and y1 >= box[3]):
                continue
            portion = 0
            mates = []
            for a, b, r, p in rails:
                ov = min(hi, b) - max(lo, a)
                if ov <= 0:
                    continue
                if abs(z - r) < 1.85:
                    portion += ov
                elif (
                    abs(z - r) <= meta["dominant_thickness_px"] * 1.5
                    and ov > 0.4 * w
                    and p["semantic"] == "concrete_beam"
                ):
                    mates.append(p)
            if portion > 0.27 * w:
                continue
            label = "concrete_beam" if mates else ""
            yield Proposal(
                "rail" if label else "stroke", box, [line(box[:2], box[2:], label)]
            )


def grid_intervals(gray, prims, meta):
    """Resolve narrow axis/beam overlaps from the integrated ink profile per bay.
    Unlike a full-sheet dilation, this preserves the interruption at a column face.
    """
    xs, ys = meta["grid_xs"], meta["grid_ys"]
    for i, g, along, across in [(0, gray, xs, ys), (1, gray.T, ys, xs)]:
        pool = [
            (
                p["bbox"][i],
                p["bbox"][i + 2],
                (p["bbox"][1 - i] + p["bbox"][3 - i]) / 2,
                p,
            )
            for p in prims
            if not p.get("deleted") and axis(p) == i
        ]

        def pt(u, v, i=i):
            return (v, u) if i else (u, v)

        for v in across:
            center = round(v)
            if not 12 < center < g.shape[0] - 12:
                continue
            near = [
                (a, b, z, p)
                for a, b, z, p in pool
                if abs(z - v) < 12 and p["semantic"] != "grid"
            ]
            for x, r in itertools.pairwise(along):
                if r - x < 65 or r - x > 420 or x < 1 or r >= g.shape[1]:
                    continue
                q = g[center - 11 : center + 12, int(x) + 12 : int(r) - 12]
                profile = 1 - np.median(q, axis=1) / 255
                z = np.arange(-11, 12) + center + 0.5
                # Two contiguous or separated tracks cannot be explained by one CAD stroke.
                if profile[9:14].sum() < 2.22:
                    continue
                for k in [1, -1]:
                    support = (z - v) * k
                    inner = (support >= 0.65) & (support <= 3.8)
                    if profile[inner].sum() < 1.2:
                        continue
                    j = np.argmax(profile * ((support < -4) & (support > -10)))
                    if profile[j] < 0.60 or support[j] > -4:
                        continue
                    rail = np.max(support[inner & (profile > 0.51)], initial=0)
                    if rail < 1.35:
                        continue
                    target = v + k * (rail - 0.48)
                    if any(
                        abs(t - target) < 1.55
                        and min(b, r) - max(a, x) > 0.45 * (r - x)
                        for a, b, t, p in near
                    ):
                        continue
                    lo = x + 7
                    hi = r - 7
                    label = "concrete_beam"
                    if any(
                        p["semantic"] == "opening"
                        and min(b, r) - max(a, x) > 0.6 * (r - x)
                        for a, b, t, p in near
                    ):
                        label = "opening"
                    yield Proposal(
                        "bay",
                        (*pt(lo, target), *pt(hi, target)),
                        [line(pt(lo, target), pt(hi, target), label)],
                    )
            # A real column has two pairs of opposite faces, not just the crossing
            # grid lines. Check dark cross-sections on all four sides of the node.
            for u in along:
                if not 16 < u < g.shape[1] - 16:
                    continue
                if not any(
                    p["semantic"] == "concrete_column" and abs((a + b) * 0.5 - u) < 5
                    for a, b, z, p in near
                ):
                    continue

                def edges(t, arr):
                    n = round(t)
                    offset = np.arange(-9, 10) + n + 0.5 - t
                    density = (arr < 155).mean(1)
                    hits = []
                    for sign in (-1, 1):
                        valid = np.where(
                            (density > 0.8)
                            & (offset * sign >= 4.2)
                            & (offset * sign <= 8.3)
                        )[0]
                        if not len(valid):
                            return []
                        hits.append(
                            float(t + offset[valid[np.argmax(sign * offset[valid])]])
                        )
                    return hits

                a = round(u)
                vs = edges(v, g[center - 9 : center + 10, a - 5 : a + 6])
                us = edges(u, g[center - 5 : center + 6, a - 9 : a + 10].T)
                if not vs or not us:
                    continue
                for t in vs:
                    if any(
                        abs(z - t) < 2.1 and min(b, us[1]) - max(a, us[0]) > 3
                        for a, b, z, p in near
                    ):
                        continue
                    yield Proposal(
                        "node",
                        (*pt(us[0], t), *pt(us[1], t)),
                        [line(pt(us[0], t), pt(us[1], t), "concrete_column")],
                    )


def steel_lattice(prims, meta):
    """Grow a bank of joists along its pitch, then inspect its transverse ties."""
    x0, y0, x1, y1 = meta["envelope"]
    for i in (1, 0):

        def rails(direction):
            for p in prims:
                if p.get("deleted") or axis(p) != direction:
                    continue
                if p["semantic"] not in ("", "steel_beam", "concrete_beam"):
                    continue
                a, b, c, d = p["bbox"]
                if not x0 < (a + c) / 2 < x1 or not y0 < (b + d) / 2 < y1:
                    continue
                if direction:
                    a, b, c, d = b, a, d, c
                yield p, a, c, (b + d) / 2

        pool = list(rails(i))
        anchors = [
            (a, b, z)
            for p, a, b, z in pool
            if p["semantic"] == "steel_beam" and b - a >= 55
        ]
        bank = []
        for p, a, b, z in pool:
            if not 48 < b - a < 245:
                continue
            if not any(abs(z - r) < 2 for u, v, r in anchors):
                continue
            if not any(
                29 < abs(z - r) < 78 and abs(u - a) + abs(v - b) < 20
                for q, u, v, r in pool
            ):
                continue
            bank.append((a, b, z))
            if p["semantic"] != "steel_beam":
                yield Proposal(
                    "joist", p["bbox"], labels={p["id"]: "steel_beam"}, review=True
                )
        for p, a, b, z in rails(1 - i):
            if p["semantic"] == "steel_beam" or not 26 < b - a < 400:
                continue
            contacts = {
                round(t)
                for u, v, t in bank
                if a - 9 <= t <= b + 9 and min(abs(u - z), abs(v - z)) < 10
            }
            if len(contacts) < 2 and not (
                contacts
                and b - a < 58
                and any(abs(t - a) < 9 or abs(t - b) < 9 for t in contacts)
            ):
                continue
            if p["semantic"] and b - a > 65:
                continue
            yield Proposal(
                "steel_panel", p["bbox"], labels={p["id"]: "steel_beam"}, review=True
            )


def square_columns(gray, prims, meta):
    """Find square cross sections from paired edge responses, including off-grid posts."""
    width = meta["dominant_thickness_px"]
    xs, ys = meta["grid_xs"], meta["grid_ys"]
    x0, y0, x1, y1 = meta["envelope"]
    rails = [
        p
        for p in prims
        if not p.get("deleted") and axis(p) is not None and 4 < p["length"] < 3 * width
    ]
    binary = (gray < 165).astype("uint8")
    centers = []
    for r in range(round(0.65 * width), round(width) + 1):

        def bars(g, r=r):
            profile = cv2.boxFilter(g, cv2.CV_16U, (2 * r - 1, 1), normalize=False)
            return np.minimum(np.roll(profile, r, axis=0), np.roll(profile, -r, axis=0))

        hits = np.minimum(bars(binary), bars(binary.T).T)
        for y, x in np.argwhere(hits >= 0.88 * (2 * r - 1)).tolist():
            if not x0 < x < x1 or not y0 < y < y1:
                continue
            if (
                min(abs(x - u) for u in xs) > width
                and min(abs(y - u) for u in ys) > width
            ):
                continue
            centers.append((hits[y, x] / (2 * r - 1), r, x + 0.5, y + 0.5))
    used = []
    for _, r, x, y in sorted(centers, reverse=True):
        if any(abs(x - a) + abs(y - b) < 12 for a, b in used):
            continue
        used.append((x, y))
        box = (x - r, y - r, x + r, y + r)
        members = list(within(rails, box, 3))
        if not members:
            continue
        labels = {}
        for i in range(2):
            for side in (-1, 1):
                z = (x if i else y) + side * r
                near = [
                    p
                    for p in members
                    if axis(p) == i
                    and abs((p["bbox"][1 - i] + p["bbox"][3 - i]) / 2 - z) < 2.2
                    and p["length"] > r
                ]
                if near:
                    for p in near:
                        if not p["semantic"]:
                            labels[p["id"]] = "concrete_column"
        if labels:
            yield Proposal("post", box, labels=labels)


def tie_ends(gray, ink, prims):
    """Recover the two short oblique tips of a repeated straight tie."""
    bars = [
        p
        for p in prims
        if not p.get("deleted")
        and p["semantic"] == "rebar"
        and axis(p) is not None
        and p["length"] > 50
    ]
    if len(bars) < 5:
        return
    span = float(np.median([p["length"] for p in bars]))
    for p in prims:
        if (
            p.get("deleted")
            or axis(p) is None
            or p["semantic"] not in ("rebar", "", "steel_beam")
        ):
            continue
        if not 0.85 * span < p["length"] < 1.08 * span:
            continue
        i = axis(p)
        a, b, c, d = p["bbox"]
        if i:
            a, b, c, d = b, a, d, c
        z = (b + d) / 2 + 0.5

        def pt(t, u, i=i):
            return (u, t) if i else (t, u)

        new = []
        for t, sign in [(a, 1), (c, -1)]:
            # Occluded tips pull the skeleton endpoints inward. Fit them independently.
            for shift in (0, 1.5, 3, 4.5, 6):
                end = t - sign * shift
                tip = pt(
                    end + sign * 0.088 * span, z + sign * (-1 if i else 1) * 0.03 * span
                )
                stroke = line(tip, pt(end, z), "rebar")
                if supported(ink, [stroke], 0.95) and supported(gray, [stroke], 0.61):
                    new.append(stroke)
                    break
        if len(new) != 2:
            continue
        box = (*pt(a - 7, z - 0.06 * span), *pt(c + 7, z + 0.06 * span))
        rem = [
            q["id"]
            for q in within(prims, box)
            if q["semantic"] in ("rebar", "")
            and q.get("length", 100) < 0.15 * span
            and min(abs(q["bbox"][i] - a), abs(q["bbox"][i + 2] - c)) < 0.1 * span
        ]
        yield Proposal("tie_tip", box, new, rem, {p["id"]: "rebar"})


def curved_voids(gray, ink, prims, meta):
    """Trace large slab cutouts after removing the axis grid on a detection copy."""
    mask = (gray < 165).astype("uint8")
    for p in prims:
        if not p.get("deleted") and p["semantic"] == "grid" and p["type"] == "line":
            cv2.line(
                mask,
                (round(p["x1"]), round(p["y1"])),
                (round(p["x2"]), round(p["y2"])),
                0,
                2,
            )
    closed = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    _, cc, stats, _ = cv2.connectedComponentsWithStats(1 - closed)
    x0, y0, x1, y1 = meta["envelope"]
    for k, (x, y, w, h, area) in enumerate(stats.tolist()):
        if not (
            x0 < x < x + w < x1
            and y0 < y < y + h < y1
            and min(w, h) > 180
            and area > 0.5 * w * h
        ):
            continue
        region = np.pad((cc[y : y + h, x : x + w] == k).astype("uint8"), 20)
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39))
        region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, disk)
        region = cv2.morphologyEx(region, cv2.MORPH_OPEN, disk)
        contours = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if not contours:
            continue
        path = max(contours, key=cv2.contourArea)
        if cv2.contourArea(path) < 0.85 * area:
            continue
        path = path.reshape(-1, 2).astype(float) + [x - 19.5, y - 19.5]
        # Smooth small notches left by cut axes and move from the white edge to the stroke center.
        sm = cv2.GaussianBlur(
            np.pad(path, ((20, 20), (0, 0)), mode="wrap"), (1, 35), 5
        )[20:-20]
        t = np.roll(sm, -3, axis=0) - np.roll(sm, 3, axis=0)
        normals = np.column_stack((-t[:, 1], t[:, 0])) / np.maximum(
            0.01, np.linalg.norm(t, axis=1)[:, None]
        )
        if (np.min(abs(normals), axis=1) > 0.17).mean() < 0.53:
            continue
        curve = sm + normals * 1.4
        dist = np.r_[
            0,
            np.cumsum(
                np.linalg.norm(np.diff(np.vstack((curve, curve[:1])), axis=0), axis=1)
            ),
        ]
        ds = np.linspace(0, dist[-1], round(dist[-1] / 7.5) + 1)
        points = np.column_stack(
            [np.interp(ds, dist, np.r_[col, col[0]]) for col in curve.T]
        )
        strokes = chain(points, "opening")
        new = [p for p in strokes if supported(ink, [p], 0.75)]
        if len(new) < 0.78 * len(strokes):
            continue
        # Long sparse oblique strokes wholly inside a void are the bent slash.
        labels = {}
        for p in within(prims, (x, y, x + w, y + h), 4):
            if (
                p["type"] != "line"
                or p["semantic"]
                or p["length"] < 35
                or axis(p) is not None
            ):
                continue
            if all(
                cv2.pointPolygonTest(path.astype("float32"), tuple(pt), True) > -6
                for pt in np.linspace((p["x1"], p["y1"]), (p["x2"], p["y2"]), 5)
            ):
                labels[p["id"]] = "opening"
        yield Proposal(
            "curved_void", (x, y, x + w, y + h), new, labels=labels, review=True
        )
