"""Repeated CAD vehicle blocks and marked stalls in an agent-selected region."""

from __future__ import annotations

import math

import numpy as np
from agent_symbols import EDITABLE, components, matches
from vector_features import angle_diff_deg, find_parallel_line_pairs, line_angle_deg

BAY = "parking_space"


def _visible(p, box):
    l, t, x, y = p["bbox"]
    return (
        not p.get("deleted")
        and box[0] <= l
        and box[1] <= t
        and x <= box[2]
        and y <= box[3]
    )


def vehicles(raw, prims, shape, box):
    """Rows of near-identical elongated, detailed symbols at arbitrary angles.

    Find on unclassified geometry so that accidental wall labels cannot break
    objects in two. Keep only original IDs whose geometry is still identical.
    """
    candidates = []
    for obj in components(raw, shape):
        w, h = obj.sides
        if not (
            w >= 25
            and 1.95 <= h / w <= 3.25
            and obj.fill >= 0.78
            and len(obj.ids) >= 20
        ):
            continue
        if sum(raw[i]["type"] == "arc" for i in obj.ids) < 3:
            continue
        candidates.append(obj)
    accepted = set()
    for obj in candidates:
        angle = math.radians(obj.angle)
        row = np.array([math.cos(angle), math.sin(angle)])
        axis = np.array([-row[1], row[0]])
        peers = []
        for other in candidates:
            if other is obj or angle_diff_deg(other.angle, obj.angle) > 7:
                continue
            delta = np.subtract(obj.center, other.center)
            if (
                abs(delta @ axis) > 0.21 * obj.sides[1]
                or not 0.83 * obj.sides[0] < abs(delta @ row) < 10 * obj.sides[0]
            ):
                continue
            if matches(other, obj):
                peers.append(other)
        if len(peers) >= 2:
            for item in [obj, *peers]:
                if not all(_visible(raw[i], box) for i in item.ids):
                    continue
                for i in item.ids:
                    p = prims[i]
                    if (
                        _visible(p, box)
                        and p["bbox"] == raw[i]["bbox"]
                        and p["semantic"] in EDITABLE | {"wall", "glass"}
                    ):
                        accepted.add(i)
    return accepted


def marked_bays(prims, box):
    """Look for a bank of parallel slots with slashes or paired wheel stops.

    Form candidate sides in drawing coordinates. Measure internal strokes in
    normalized slot coordinates and require repeated, adjacent matching bays.
    """
    pool = [
        p
        for p in prims
        if _visible(p, box)
        and p["semantic"] in EDITABLE | {"wall", "glass"}
        and p["type"] == "line"
    ]
    dividers = [p["id"] for p in pool if 48 <= p["length"] <= 500]
    if len(dividers) < 3:
        return set()
    lines = np.array(
        [[p["x1"], p["y1"], p["x2"], p["y2"]] for p in pool], np.float64
    ).reshape(-1, 2, 2)
    ids = np.array([p["id"] for p in pool])
    proposals = []
    for i, j, gap, overlap in find_parallel_line_pairs(
        prims, dividers, 16.0, 300.0, 40.0, ang_tol_deg=2.5
    ):
        a, b = prims[i], prims[j]
        length = max(a["length"], b["length"])
        if overlap < 0.80 * length or not 0.32 * length <= gap <= 0.65 * length:
            continue
        mid = np.array([(a["x1"] + a["x2"]) / 2, (a["y1"] + a["y2"]) / 2])
        unit = (np.array([a["x2"], a["y2"]]) - mid) * 2 / a["length"]
        normal = np.array([-unit[1], unit[0]])
        if np.dot([b["x1"] - mid[0], b["y1"] - mid[1]], normal) < 0:
            normal = -normal
        # Normalized long direction u from 0..1, perpendicular v from 0..1.
        delta = lines - mid
        u = delta @ unit / length + 0.5
        v = delta @ normal / gap
        du, dv = np.abs(u[:, 0] - u[:, 1]), np.abs(v[:, 0] - v[:, 1])
        mu, mv = u.mean(1), v.mean(1)
        diagonal = (
            (du > 0.75)
            & (du < 1.17)
            & (dv > 0.73)
            & (dv < 1.18)
            & (abs(mu - 0.5) < 0.10)
            & (abs(mv - 0.5) < 0.11)
        )
        stops = (
            (du < 0.04)
            & (dv > 0.5)
            & (dv < 0.93)
            & (abs(mv - 0.5) < 0.10)
            & (abs(mu - 0.5) > 0.36)
            & (abs(mu - 0.5) < 0.485)
        )
        kind = None
        indices = set()
        if np.count_nonzero(diagonal) == 1:
            kind = "stripe"
            indices.update(ids[diagonal].tolist())
        elif np.count_nonzero(stops) >= 2:
            lines_near = mu[stops]
            if any(0.01 < abs(l - r) < 0.085 for l in lines_near for r in lines_near):
                kind = "stop"
                indices.update(ids[stops].tolist())
        if not kind:
            continue
        # An end may span two or three adjacent bays. Never take a whole
        # building edge or a line independently protected as a grid.
        ends = (
            (du < 0.04)
            & (abs(abs(mu - 0.5) - 0.5) < 0.09)
            & (dv > 0.84)
            & (dv < 3.45)
            & (np.min(v, 1) < 0.13)
            & (np.max(v, 1) > 0.87)
        )
        indices.update(ids[ends].tolist())
        indices.update([i, j])
        proposals.append((kind, i, j, gap, length, indices))

    accepted = set()
    for kind, i, j, gap, length, ids_here in proposals:
        peers = 0
        adjacent = 0
        for typ, a, b, pitch, size, _ in proposals:
            if (
                kind != typ
                or abs(pitch - gap) > 0.14 * gap
                or abs(size - length) > 0.18 * length
            ):
                continue
            if angle_diff_deg(line_angle_deg(prims[i]), line_angle_deg(prims[a])) > 3:
                continue
            peers += 1
            adjacent += int(len({a, b} & {i, j}) == 1)
        if peers >= 3 and adjacent:
            accepted.update(ids_here)
    return accepted


def _stripes(raw, prims, shape, box):
    """Repeated blocks of at least two equal, singly crossed narrow slots."""
    blocks = []
    for obj in components(raw, shape):
        lines = [
            raw[i]
            for i in obj.ids
            if raw[i]["type"] == "line" and raw[i]["length"] > 38
        ]
        if not 5 <= len(lines) <= 22:
            continue
        for p in lines:
            theta = line_angle_deg(p)
            length = p["length"]
            parallels = [
                q
                for q in lines
                if angle_diff_deg(theta, line_angle_deg(q)) <= 3
                and 0.86 <= q["length"] / length <= 1.16
            ]
            if len(parallels) < 3:
                continue
            slashes = [
                q
                for q in lines
                if 16 <= angle_diff_deg(theta, line_angle_deg(q)) <= 35
                and 0.84 <= q["length"] / length <= 1.40
            ]
            if len(slashes) < 2 or len(slashes) > len(parallels):
                continue
            # Reject crossed elevator shafts and mirror-image hatching.
            if any(
                angle_diff_deg(line_angle_deg(q), line_angle_deg(slashes[0])) > 4
                for q in slashes
            ):
                continue
            blocks.append((theta, length, obj))
            break
    result = set()
    for theta, length, obj in blocks:
        if (
            sum(
                angle_diff_deg(a, theta) < 3 and abs(b - length) < 0.20 * length
                for a, b, _ in blocks
            )
            < 3
        ):
            continue
        if all(_visible(raw[i], box) for i in obj.ids):
            result.update(
                i
                for i in obj.ids
                if _visible(prims[i], box)
                and prims[i]["bbox"] == raw[i]["bbox"]
                and prims[i]["semantic"] in EDITABLE | {"wall", "elevator", "glass"}
            )
    return result


def parking_changes(raw, prims, shape, box, *, garage_cue=False):
    """Require corroboration before replacing detector labels in parking banks."""
    if not raw:
        return {}
    cars = vehicles(raw, prims, shape, box)
    stripes = _stripes(raw, prims, shape, box)
    if not (garage_cue or cars or stripes):
        return {}
    hits = marked_bays(prims, box) | cars | stripes
    return {i: BAY for i in sorted(hits) if prims[i]["semantic"] != BAY}
