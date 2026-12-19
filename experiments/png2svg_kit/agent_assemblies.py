"""Geometric evidence for model-chosen repeated assemblies.

Each proposal is tied to the input drawing. The model supplies the interpretation
of a repeated object, never the position of a primitive or its coordinates.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import cv2
import numpy as np
from agent_parking import parking_changes
from agent_symbols import _anchor, components
from cad_blocks import Proposal, circle, line
from svg_compiler_v4 import draw_prim


def angular_ink(gray, cx, cy, radii, n):
    a = np.arange(n) * 2 * np.pi / n
    x = (cx + np.outer(radii, np.cos(a))).astype(np.float32)
    y = (cy + np.outer(radii, np.sin(a))).astype(np.float32)
    return cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderValue=255) < 165


def round_seating(gray, prims):
    """A circular center with a coherent ring of distinct repeated objects."""
    out = []
    centers = np.array(
        [
            [(p["bbox"][0] + p["bbox"][2]) / 2, (p["bbox"][1] + p["bbox"][3]) / 2]
            for p in prims
        ]
    )
    for p in prims:
        if p.get("deleted") or p["type"] != "circle" or not 10 <= p["r"] <= 135:
            continue
        if p["semantic"] not in {"", "annotation", "chair", "table", "toilet"}:
            continue
        cx, cy, r = p["cx"], p["cy"], p["r"]
        # Ignore numbered axis bubbles. Require an empty center.
        if angular_ink(gray, cx, cy, np.linspace(0.12, 0.8, 12) * r, 64).mean() > 0.04:
            continue
        shell = angular_ink(gray, cx, cy, np.linspace(1.08, 2.25, 38) * r, 360)
        freq = np.abs(np.fft.rfft(shell.mean(0)))
        count = int(freq[3:13].argmax()) + 3
        if (
            freq[0] < 20
            or freq[count] < 0.24 * freq[0]
            or max(freq[1:count]) > 0.42 * freq[count]
        ):
            continue
        # Require a pattern supported across individual sectors, not just a peak.
        patch = (np.arange(360) * count // 360).astype(int)
        sectors = np.bincount(patch, weights=shell.mean(0))
        if sectors.min() < 0.60 * sectors.max():
            continue
        distances = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy) / r
        ids = []
        for i in np.where((distances > 1.0) & (distances < 2.22))[0].tolist():
            q = prims[i]
            if q.get("deleted") or q["semantic"] not in {
                "",
                "annotation",
                "chair",
                "toilet",
                "urinal",
                "sink",
                "table",
            }:
                continue
            l, t, x, y = q["bbox"]
            if max(x - l, y - t) > r * 1.15:
                continue
            ids.append(i)
        if len(ids) < count * 3:
            continue
        labels = {p["id"]: "table", **dict.fromkeys(ids, "chair")}
        labels = {i: c for i, c in labels.items() if prims[i]["semantic"] != c}
        if labels:
            box = tuple(
                round(a)
                for a in [cx - r * 2.4, cy - r * 2.4, cx + r * 2.4, cy + r * 2.4]
            )
            out.append((count, Proposal("seating", box, labels=labels)))
    if not out:
        return []
    mode, hits = Counter(n for n, _ in out).most_common(1)[0]
    return [p for n, p in out if n == mode] if hits >= 2 else []


def local_fidelity(gray, box, items, prior):
    """Ink coverage in both directions, using a finer tolerance than the full view."""
    x, y, r, b = box
    region = gray[y:b, x:r]
    new = np.zeros_like(region)
    for q in items:
        draw_prim(new, q, x, y, 1.0, (255, 255, 255), 1)
    truth = (region < 160).astype(np.uint8)
    pred = (new > 75).astype(np.uint8)
    if not np.any(pred) or not np.any(truth):
        return False
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    before = np.zeros_like(region)
    for q in prior:
        draw_prim(before, q, x, y, 1.0, (255, 255, 255), 1)
    # Other objects can cross the patch. Only the original owned strokes
    # are at risk of being lost, so measure recall on their actual support.
    owned = (before > 45) & (truth > 0)
    return (
        np.any(owned)
        and cv2.dilate(truth, kernel)[pred > 0].mean() >= 0.96
        and cv2.dilate(pred, kernel)[owned].mean() >= 0.96
    )


def cross_marks(gray, prims):
    """Recover compact concentric marks crossed by two complete diameter lines."""
    out = []
    for symbol in components(prims, gray.shape):
        x, y, r, b = symbol.box
        if (
            not 12 <= min(r - x, b - y)
            or max(r - x, b - y) > 50
            or min(r - x, b - y) < 0.58 * max(r - x, b - y)
        ):
            continue
        if not all(
            prims[i]["semantic"] in {"", "annotation", "sink", "toilet", "chair"}
            for i in symbol.ids
        ):
            continue
        tile = gray[y:b, x:r]
        dots = np.argwhere(tile < 150)
        if len(dots) < 20:
            continue
        y0, x0 = (dots.min(0) + dots.max(0)) / 2
        cx, cy = x + x0, y + y0
        dims = dots.max(0) - dots.min(0) + 1
        radii = np.arange(0, max(dims) * 0.7, 0.25)
        ink = angular_ink(gray, cx, cy, radii, 96)
        profile = ink.mean(1)
        band = np.flatnonzero((profile >= 0.78) & (radii >= min(dims) * 0.245))
        if not len(band):
            continue
        near, far = int(band[0]), int(band[-1])
        if not 0.29 * min(dims) <= radii[far] <= 0.55 * min(dims) or radii[far] < 3:
            continue
        # Non-empty quadrants with a clear gap between the center cross and rim.
        if min(profile[3 : near + 1], default=1.0) > 0.70:
            continue
        axes = ink[1 : near + 1].mean(0).reshape(4, -1).min(0)
        if axes.max() < 0.8 or profile[0] < 0.8:
            continue
        # Choose rays using the shortest of the four diameter half-lines.
        evidence = np.cumprod(ink, axis=0).sum(0).reshape(4, -1)
        scores = evidence.min(0) + 0.1 * evidence.mean(0)
        direction = int(scores.argmax())
        if scores[direction] < 0.75 * far:
            continue
        angle = direction * 2 * math.pi / 96
        item = []
        for a in (angle, angle + math.pi / 2):
            unit = np.array([math.cos(a), math.sin(a)])
            d = np.array([cx, cy])
            # Fit to outer extent of the actual ink in the two directions.
            lengths = []
            for sign in [-1, 1]:
                rel = (dots[:, ::-1] - [x0, y0]) @ (sign * unit)
                lengths.append(max(radii[far], min(rel.max(), radii[far] * 1.9)))
            item.append(line(d - unit * lengths[0], d + unit * lengths[1], ""))
        # A band wider than a single CAD stroke can contain two adjacent circles.
        if radii[far] - radii[near] > 2.4:
            ring_radii = [radii[near] + 0.5, radii[far] - 0.5]
        else:
            ring_radii = [0.5 * (radii[near] + radii[far])]
        item.extend(circle(cx, cy, rad, "") for rad in ring_radii)
        if local_fidelity(gray, symbol.box, item, [prims[i] for i in symbol.ids]):
            out.append(Proposal("cross_marks", symbol.box, add=item, remove=symbol.ids))
    return out if len(out) >= 4 else []


def parking(gray, raw, prims, texts):
    h, w = gray.shape
    cue = any(
        any(k in t["text"] for k in ("停车场", "车库", "汽车坡道", "车位"))
        for t in texts
        if not t.get("deleted")
    )
    changes = parking_changes(raw, prims, gray.shape, (0, 0, w, h), garage_cue=cue)
    if not changes:
        return []
    canvas = np.zeros((h, w), np.uint8)
    for i in changes:
        draw_prim(canvas, prims[i], 0, 0, 1.0, (255, 255, 255), 4)
    _, index, stats, _ = cv2.connectedComponentsWithStats(canvas)
    # Keep distinct exemplars for the blind visual check. A component can
    # contain an entire row of bays or just the vehicle inside a stall.
    grouped = defaultdict(dict)
    for i, label in changes.items():
        x, y = map(round, _anchor(prims[i]))
        if 0 <= x < w and 0 <= y < h and index[y, x]:
            grouped[int(index[y, x])][i] = label
    out = []
    for j in sorted(grouped, key=lambda j: -stats[j, 4]):
        x, y, width, height = map(int, stats[j, :4])
        out.append(
            Proposal("parking", (x, y, x + width, y + height), labels=grouped[j])
        )
    return out
