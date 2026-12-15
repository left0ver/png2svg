"""Vector-Primitive Geometric & Topological Feature Engine for CAD Semantic Analysis.

100% offline, pure NumPy / OpenCV / math (zero PyTorch).
Provides:
- Rotation-invariant canonical plan axis detection (handles 0/90 and rotated plans like 15/105 deg).
- Scale-invariant dominant double-line thickness estimation (excludes multi-pane window sub-gaps!).
- Fast angle-bucketed parallel line pair finding.
- Segmented-edge orthogonal rectangle finder (adaptive short-edge angle tolerance & min_seg_len).
- Flush-on-beam / flush-on-wall 3-sided U-column detector (recovers columns merged with beam/wall edges!).
- Beam/wall-aware X-crossed & diagonal-hatched opening detector.
- Endpoint adjacency & per-primitive feature extraction.
"""

from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np


def line_angle_deg(p: dict[str, Any]) -> float:
    return math.degrees(math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"])) % 180.0


def angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def estimate_dominant_axes(prims: list[dict[str, Any]]) -> tuple[float, float]:
    """Find dominant orthogonal plan axes (theta0 in [0, 90), theta1 = theta0 + 90)."""
    hist = np.zeros(900, dtype=np.float64)
    for p in prims:
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if L < 25.0:
            continue
        a = line_angle_deg(p) % 90.0
        b = int(round(a * 10.0)) % 900
        hist[b] += min(L, 800.0)
    if hist.sum() <= 0.0:
        return 0.0, 90.0
    ker = np.ones(21, dtype=np.float64)
    padded = np.concatenate([hist[-10:], hist, hist[:10]])
    smooth = np.convolve(padded, ker, mode="valid")
    best_bin = int(np.argmax(smooth))
    theta0 = best_bin / 10.0
    if theta0 <= 1.2 or theta0 >= 88.8:
        theta0 = 0.0
    return theta0, (theta0 + 90.0) % 180.0


def rotate_point(x: float, y: float, theta_deg: float) -> tuple[float, float]:
    if theta_deg == 0.0:
        return x, y
    rad = math.radians(theta_deg)
    c, s = math.cos(rad), math.sin(rad)
    return x * c + y * s, -x * s + y * c


def find_parallel_line_pairs(
    prims: list[dict[str, Any]],
    candidate_ids: list[int],
    min_gap: float,
    max_gap: float,
    min_overlap: float,
    ang_tol_deg: float = 2.0,
    max_gap_skew: float = 3.5,
) -> list[tuple[int, int, float, float]]:
    """Return list of (pid_a, pid_b, perp_gap, overlap_len) for parallel overlapping line pairs."""
    by_ang: dict[int, list[tuple[int, float, float, float, float, float, float]]] = collections.defaultdict(list)
    for pid in candidate_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        dx, dy = p["x2"] - p["x1"], p["y2"] - p["y1"]
        L = math.hypot(dx, dy)
        if L < min_overlap * 0.7:
            continue
        ang = math.atan2(dy, dx) % math.pi
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        rho = p["x1"] * nx + p["y1"] * ny
        t0, t1 = p["x1"] * ux + p["y1"] * uy, p["x2"] * ux + p["y2"] * uy
        if t0 > t1:
            t0, t1 = t1, t0
        b = int(round(math.degrees(ang))) % 180
        by_ang[b].append((pid, ang, rho, t0, t1, ux, uy))

    pairs: list[tuple[int, int, float, float]] = []
    seen: set[tuple[int, int]] = set()
    ang_rad = math.radians(ang_tol_deg)

    for b, items in by_ang.items():
        cands = items + by_ang.get((b + 1) % 180, []) + by_ang.get((b + 2) % 180, [])
        for i in range(len(items)):
            pid1, a1, r1, t0, t1, ux1, uy1 = items[i]
            nx1, ny1 = -uy1, ux1
            for j in range(len(cands)):
                pid2, a2, r2, s0, s1, ux2, uy2 = cands[j]
                if pid1 >= pid2:
                    continue
                da = abs(a1 - a2)
                da = min(da, math.pi - da)
                if da > ang_rad:
                    continue
                p2 = prims[pid2]
                d1 = abs(p2["x1"] * nx1 + p2["y1"] * ny1 - r1)
                d2 = abs(p2["x2"] * nx1 + p2["y2"] * ny1 - r1)
                gap = 0.5 * (d1 + d2)
                if not (min_gap <= gap <= max_gap) or abs(d1 - d2) > max_gap_skew:
                    continue
                q0 = p2["x1"] * ux1 + p2["y1"] * uy1
                q1 = p2["x2"] * ux1 + p2["y2"] * uy1
                if q0 > q1:
                    q0, q1 = q1, q0
                ov = min(t1, q1) - max(t0, q0)
                if ov >= min_overlap:
                    key = (pid1, pid2)
                    if key not in seen:
                        seen.add(key)
                        pairs.append((pid1, pid2, gap, ov))
    return pairs


def estimate_dominant_thickness(
    prims: list[dict[str, Any]],
    env: tuple[float, float, float, float],
    min_len: float = 35.0,
    min_gap: float = 7.0,
    max_gap: float = 38.0,
) -> float:
    """Estimate true dominant double-line wall/beam thickness (excludes 3-4 line window sub-gaps!).

    Key insight: a pure 2-line wall/beam pair has tight-neighbor degree == 1 (neither line has an
    extra inner pane line between them!). Filtering out high-degree window tracks gives the EXACT
    canonical wall/beam thickness across all scales (8.8px, 10.7px, 13.9px, 15.8px, 23.5px).
    """
    cand = []
    for i, p in enumerate(prims):
        if p["type"] != "line" or p.get("length", 0.0) < min_len:
            continue
        cx = 0.5 * (p["x1"] + p["x2"])
        cy = 0.5 * (p["y1"] + p["y2"])
        if env[0] <= cx <= env[2] and env[1] <= cy <= env[3]:
            cand.append(i)
    if len(cand) < 4:
        return 12.0

    # First spot lines participating in tight multi-pane clusters (gap 1.6..6.8px -> window panes/stairs)
    tight = find_parallel_line_pairs(prims, cand, min_gap=1.6, max_gap=6.8, min_overlap=min_len * 0.65, ang_tol_deg=1.8)
    tight_deg: collections.Counter[int] = collections.Counter()
    for a, b, _g, _o in tight:
        tight_deg[a] += 1
        tight_deg[b] += 1

    # Pure wall/beam candidate pairs (gap in [min_gap, max_gap]) excluding tight multi-pane lines
    pairs = find_parallel_line_pairs(prims, cand, min_gap=min_gap, max_gap=max_gap, min_overlap=min_len * 0.70, ang_tol_deg=1.8)
    pure_pairs = [(a, b, g, ov) for a, b, g, ov in pairs if tight_deg[a] == 0 and tight_deg[b] == 0]
    use_pairs = pure_pairs if len(pure_pairs) >= 6 else pairs
    if not use_pairs:
        # Fallback if a super-dense plan only has <7px walls
        use_pairs = find_parallel_line_pairs(prims, cand, min_gap=4.0, max_gap=max_gap, min_overlap=min_len * 0.65, ang_tol_deg=1.8)
    if not use_pairs:
        return 12.0

    hist = np.zeros(int(max_gap) + 5, dtype=np.float64)
    for _a, _b, gap, ov in use_pairs:
        b = int(round(gap))
        if 0 <= b < len(hist):
            hist[b] += min(ov, 450.0)
    if hist.sum() <= 0:
        return 12.0
    smooth = np.convolve(hist, np.array([0.4, 1.0, 0.4]), mode="same")
    peak = int(np.argmax(smooth))
    num, den = 0.0, 0.0
    for _a, _b, gap, ov in use_pairs:
        if abs(gap - peak) <= 1.8:
            w = min(ov, 450.0)
            num += gap * w
            den += w
    return float(num / den) if den > 0 else float(peak)


def _merge_virtual_collinear(
    segs: list[tuple[int, float, float, float]],
    coord_tol: float = 2.5,
    gap_tol: float = 12.0,
) -> list[tuple[float, float, float, list[int]]]:
    if not segs:
        return []
    segs_s = sorted(segs, key=lambda x: (x[3], x[1]))
    groups: list[list[tuple[int, float, float, float]]] = []
    for s in segs_s:
        if not groups or abs(s[3] - groups[-1][0][3]) > coord_tol:
            groups.append([s])
        else:
            groups[-1].append(s)

    out: list[tuple[float, float, float, list[int]]] = []
    for g in groups:
        g.sort(key=lambda x: x[1])
        cur_a, cur_b, cur_c, cur_pids = g[0][1], g[0][2], [g[0][3]], [g[0][0]]
        for pid, a, b, c in g[1:]:
            if a <= cur_b + gap_tol:
                cur_b = max(cur_b, b)
                cur_c.append(c)
                cur_pids.append(pid)
            else:
                out.append((cur_a, cur_b, float(np.mean(cur_c)), cur_pids))
                cur_a, cur_b, cur_c, cur_pids = a, b, [c], [pid]
        out.append((cur_a, cur_b, float(np.mean(cur_c)), cur_pids))
    return out


def compute_box_ink_fill(gray: np.ndarray | None, bbox: tuple[float, float, float, float], pad_in: int = 2) -> float:
    if gray is None:
        return 0.0
    H, W = gray.shape[:2]
    x0 = max(0, int(round(bbox[0])) + pad_in)
    y0 = max(0, int(round(bbox[1])) + pad_in)
    x1 = min(W, int(round(bbox[2])) - pad_in)
    y1 = min(H, int(round(bbox[3])) - pad_in)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0
    crop = gray[y0:y1, x0:x1]
    return float((crop < 175).mean())


def find_canonical_rectangles(
    prims: list[dict[str, Any]],
    cand_ids: list[int],
    theta0: float = 0.0,
    min_side: float = 8.0,
    max_side: float = 160.0,
    corner_tol: float = 5.5,
    max_aspect: float = 4.5,
    allow_segmented: bool = True,
    min_seg_len: float = 2.2,
    gray: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Find closed 4-sided rectangles aligned with canonical plan axes (theta0, theta0+90).

    Uses adaptive angle tolerance (6.0 deg for short L<22px segments, 3.2 deg for longer ones)
    and optional `min_seg_len` so short annotation ticks never corrupt large foundation edges!
    """
    theta1 = (theta0 + 90.0) % 180.0
    u_segs: list[tuple[int, float, float, float]] = []
    v_segs: list[tuple[int, float, float, float]] = []

    for pid in cand_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if L < min_seg_len or L > max_side * 1.15:
            continue
        ang = line_angle_deg(p)
        ang_tol = 6.2 if L < 22.0 else 3.2
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= ang_tol:
            u_segs.append((pid, min(u1, u2), max(u1, u2), 0.5 * (v1 + v2)))
        elif angle_diff_deg(ang, theta1) <= ang_tol:
            v_segs.append((pid, min(v1, v2), max(v1, v2), 0.5 * (u1 + u2)))

    h_edges: list[tuple[float, float, float, list[int], bool]] = []
    v_edges: list[tuple[float, float, float, list[int], bool]] = []
    for pid, a, b, c in u_segs:
        if min_side * 0.72 <= (b - a) <= max_side * 1.08:
            h_edges.append((a, b, c, [pid], True))
    for pid, a, b, c in v_segs:
        if min_side * 0.72 <= (b - a) <= max_side * 1.08:
            v_edges.append((a, b, c, [pid], True))

    if allow_segmented:
        gap_b = min(28.0, max(5.0, min_side * 0.55))
        for a, b, c, pids in _merge_virtual_collinear(u_segs, coord_tol=2.8, gap_tol=gap_b):
            if len(pids) >= 2 and min_side <= (b - a) <= max_side * 1.08:
                h_edges.append((a, b, c, pids, False))
        for a, b, c, pids in _merge_virtual_collinear(v_segs, coord_tol=2.8, gap_tol=gap_b):
            if len(pids) >= 2 and min_side <= (b - a) <= max_side * 1.08:
                v_edges.append((a, b, c, pids, False))

    v_by_u: dict[int, list[int]] = collections.defaultdict(list)
    for idx, (_va, _vb, u_c, _pids, _ex) in enumerate(v_edges):
        v_by_u[int(u_c // 12.0)].append(idx)

    h_edges.sort(key=lambda e: (0 if e[4] else 1, e[2], e[0]))

    rects: list[dict[str, Any]] = []
    seen_boxes: list[tuple[float, float, float, float]] = []

    for i in range(len(h_edges)):
        u0a, u1a, va, pids_a, ex_a = h_edges[i]
        wa = u1a - u0a
        if wa < min_side * 0.80 or wa > max_side:
            continue
        for j in range(i + 1, len(h_edges)):
            u0b, u1b, vb, pids_b, ex_b = h_edges[j]
            dv = abs(vb - va)
            if dv < min_side * 0.80:
                continue
            if dv > max_side:
                if ex_a and ex_b and vb > va + max_side:
                    break
                continue
            if abs(u0a - u0b) > corner_tol or abs(u1a - u1b) > corner_tol:
                continue
            if set(pids_a) & set(pids_b):
                continue
            ul, ur = 0.5 * (u0a + u0b), 0.5 * (u1a + u1b)
            vt, vb_ = min(va, vb), max(va, vb)
            w, h = ur - ul, vb_ - vt
            if not (min_side <= w <= max_side and min_side <= h <= max_side):
                continue
            ar = w / max(1.0, h)
            if not (1.0 / max_aspect <= ar <= max_aspect):
                continue
            if any(
                abs(ul - su0) <= 4.5 and abs(ur - su1) <= 4.5 and abs(vt - sv0) <= 4.5 and abs(vb_ - sv1) <= 4.5
                for su0, sv0, su1, sv1 in seen_boxes
            ):
                continue

            def _find_v(target_u: float):
                best = None
                bu = int(target_u // 12.0)
                for db in (-1, 0, 1):
                    for vi in v_by_u.get(bu + db, ()):
                        v0, v1, uc, vpids, vex = v_edges[vi]
                        if abs(uc - target_u) > corner_tol:
                            continue
                        if abs(v0 - vt) <= corner_tol and abs(v1 - vb_) <= corner_tol:
                            score = (0 if vex else 1, abs(uc - target_u) + abs(v0 - vt) + abs(v1 - vb_))
                            if best is None or score < best[0]:
                                best = (score, vpids, vex)
                return best

            lv = _find_v(ul)
            if lv is None:
                continue
            rv = _find_v(ur)
            if rv is None:
                continue
            all_pids = sorted(set(pids_a) | set(pids_b) | set(lv[1]) | set(rv[1]))
            xs0 = [prims[k]["bbox"][0] for k in all_pids]
            ys0 = [prims[k]["bbox"][1] for k in all_pids]
            xs1 = [prims[k]["bbox"][2] for k in all_pids]
            ys1 = [prims[k]["bbox"][3] for k in all_pids]
            bbox_orig = (min(xs0), min(ys0), max(xs1), max(ys1))
            fill = compute_box_ink_fill(gray, bbox_orig, pad_in=2 if min(w, h) >= 12 else 1)
            seen_boxes.append((ul, vt, ur, vb_))
            rects.append(
                {
                    "pids": all_pids,
                    "bbox_orig": bbox_orig,
                    "bbox_uv": (ul, vt, ur, vb_),
                    "w": w,
                    "h": h,
                    "cx": 0.5 * (bbox_orig[0] + bbox_orig[2]),
                    "cy": 0.5 * (bbox_orig[1] + bbox_orig[3]),
                    "u_c": 0.5 * (ul + ur),
                    "v_c": 0.5 * (vt + vb_),
                    "fill_ratio": fill,
                    "exact4": bool(ex_a and ex_b and lv[2] and rv[2] and len(all_pids) == 4),
                }
            )
    return rects


def find_flush_u_columns(
    prims: list[dict[str, Any]],
    support_ids: set[int],
    cand_ids: list[int],
    theta0: float,
    min_side: float,
    max_side: float,
    corner_tol: float = 5.5,
    max_aspect: float = 3.0,
    gray: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Detect 3-sided U-shaped columns whose 4th side was collinear-merged into a long beam or wall line!

    Example: A 56x56 concrete column flush with a horizontal beam has 3 standalone edges
    (top, left, right) while its bottom edge is part of the continuous horizontal beam line.
    We verify that a support line strictly spans the open 4th edge, and return ONLY the 3
    (non-support) column edge pids!
    """
    if not support_ids or not cand_ids:
        return []
    theta1 = (theta0 + 90.0) % 180.0

    # Index long support lines (beams/walls) along theta0 (H) and theta1 (V)
    sup_h: list[tuple[float, float, float]] = []  # (u0, u1, v)
    sup_v: list[tuple[float, float, float]] = []  # (v0, v1, u)
    for pid in support_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        ang = line_angle_deg(p)
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= 3.0:
            sup_h.append((min(u1, u2), max(u1, u2), 0.5 * (v1 + v2)))
        elif angle_diff_deg(ang, theta1) <= 3.0:
            sup_v.append((min(v1, v2), max(v1, v2), 0.5 * (u1 + u2)))

    # Collect candidate unlabeled edges (exact + virtually merged collinear pieces!)
    u_segs = []
    v_segs = []
    for pid in cand_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if L < 4.0 or L > max_side * 1.15:
            continue
        ang = line_angle_deg(p)
        ang_tol = 8.0 if L < 22.0 else 3.2
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= ang_tol:
            u_segs.append((pid, min(u1, u2), max(u1, u2), 0.5 * (v1 + v2)))
        elif angle_diff_deg(ang, theta1) <= ang_tol:
            v_segs.append((pid, min(v1, v2), max(v1, v2), 0.5 * (u1 + u2)))

    h_edges: list[tuple[float, float, float, list[int]]] = []
    v_edges: list[tuple[float, float, float, list[int]]] = []
    for pid, a, b, c in u_segs:
        if min_side * 0.78 <= (b - a) <= max_side * 1.08:
            h_edges.append((a, b, c, [pid]))
    for pid, a, b, c in v_segs:
        if min_side * 0.78 <= (b - a) <= max_side * 1.08:
            v_edges.append((a, b, c, [pid]))
    gap_b = min(26.0, max(5.0, min_side * 0.55))
    for a, b, c, pids in _merge_virtual_collinear(u_segs, coord_tol=2.8, gap_tol=gap_b):
        if len(pids) >= 2 and min_side <= (b - a) <= max_side * 1.08:
            h_edges.append((a, b, c, pids))
    for a, b, c, pids in _merge_virtual_collinear(v_segs, coord_tol=2.8, gap_tol=gap_b):
        if len(pids) >= 2 and min_side <= (b - a) <= max_side * 1.08:
            v_edges.append((a, b, c, pids))

    def _has_h_support(u0: float, u1: float, v_tgt: float) -> bool:
        for su0, su1, sv in sup_h:
            if abs(sv - v_tgt) <= corner_tol and su0 <= u0 + corner_tol and su1 >= u1 - corner_tol:
                return True
        return False

    def _has_v_support(v0: float, v1: float, u_tgt: float) -> bool:
        for sv0, sv1, su in sup_v:
            if abs(su - u_tgt) <= corner_tol and sv0 <= v0 + corner_tol and sv1 >= v1 - corner_tol:
                return True
        return False

    v_by_u: dict[int, list[int]] = collections.defaultdict(list)
    for idx, (_va, _vb, uc, _pids) in enumerate(v_edges):
        v_by_u[int(uc // 12.0)].append(idx)
    h_by_v: dict[int, list[int]] = collections.defaultdict(list)
    for idx, (_ua, _ub, vc, _pids) in enumerate(h_edges):
        h_by_v[int(vc // 12.0)].append(idx)

    out: list[dict[str, Any]] = []
    seen_uv: list[tuple[float, float, float, float]] = []

    def _add_u_box(ul: float, vt: float, ur: float, vb: float, pids: list[int]):
        w, h = ur - ul, vb - vt
        if not (min_side <= w <= max_side and min_side <= h <= max_side):
            return
        ar = w / max(1.0, h)
        if not (1.0 / max_aspect <= ar <= max_aspect):
            return
        if any(
            abs(ul - su0) <= 5.0 and abs(ur - su1) <= 5.0 and abs(vt - sv0) <= 5.0 and abs(vb - sv1) <= 5.0
            for su0, sv0, su1, sv1 in seen_uv
        ):
            return
        all_p = sorted(set(pids))
        xs0 = [prims[k]["bbox"][0] for k in all_p]
        ys0 = [prims[k]["bbox"][1] for k in all_p]
        xs1 = [prims[k]["bbox"][2] for k in all_p]
        ys1 = [prims[k]["bbox"][3] for k in all_p]
        bbox_orig = (min(xs0), min(ys0), max(xs1), max(ys1))
        seen_uv.append((ul, vt, ur, vb))
        out.append(
            {
                "pids": all_p,
                "bbox_orig": bbox_orig,
                "bbox_uv": (ul, vt, ur, vb),
                "w": w,
                "h": h,
                "cx": 0.5 * (bbox_orig[0] + bbox_orig[2]),
                "cy": 0.5 * (bbox_orig[1] + bbox_orig[3]),
                "u_c": 0.5 * (ul + ur),
                "v_c": 0.5 * (vt + vb),
                "fill_ratio": compute_box_ink_fill(gray, bbox_orig, pad_in=2 if min(w, h) >= 12 else 1),
                "exact4": False,
                "u_shape": True,
            }
        )

    # Case 1: H edge + Left V + Right V closed by a horizontal support line at open end!
    for u0, u1, vc, hpids in h_edges:
        left_cands = []
        right_cands = []
        for db in (-1, 0, 1):
            for vi in v_by_u.get(int(u0 // 12.0) + db, ()):
                v0, v1, uc, vpids = v_edges[vi]
                if abs(uc - u0) <= corner_tol and (abs(v0 - vc) <= corner_tol or abs(v1 - vc) <= corner_tol):
                    left_cands.append((v0, v1, uc, vpids))
            for vi in v_by_u.get(int(u1 // 12.0) + db, ()):
                v0, v1, uc, vpids = v_edges[vi]
                if abs(uc - u1) <= corner_tol and (abs(v0 - vc) <= corner_tol or abs(v1 - vc) <= corner_tol):
                    right_cands.append((v0, v1, uc, vpids))
        for lv0, lv1, luc, lvpids in left_cands:
            for rv0, rv1, ruc, rvpids in right_cands:
                if abs(lv0 - rv0) <= corner_tol and abs(lv1 - rv1) <= corner_tol:
                    vt = 0.5 * (lv0 + rv0)
                    vb = 0.5 * (lv1 + rv1)
                    open_v = vb if abs(vc - vt) <= abs(vc - vb) else vt
                    if _has_h_support(luc, ruc, open_v):
                        _add_u_box(luc, vt, ruc, vb, hpids + lvpids + rvpids)

    # Case 2: V edge + Top H + Bottom H closed by a vertical support line at open end!
    for v0, v1, uc, vpids in v_edges:
        top_cands = []
        bot_cands = []
        for db in (-1, 0, 1):
            for hi in h_by_v.get(int(v0 // 12.0) + db, ()):
                u0, u1, vc, hpids = h_edges[hi]
                if abs(vc - v0) <= corner_tol and (abs(u0 - uc) <= corner_tol or abs(u1 - uc) <= corner_tol):
                    top_cands.append((u0, u1, vc, hpids))
            for hi in h_by_v.get(int(v1 // 12.0) + db, ()):
                u0, u1, vc, hpids = h_edges[hi]
                if abs(vc - v1) <= corner_tol and (abs(u0 - uc) <= corner_tol or abs(u1 - uc) <= corner_tol):
                    bot_cands.append((u0, u1, vc, hpids))
        for tu0, tu1, tvc, thpids in top_cands:
            for bu0, bu1, bvc, bhpids in bot_cands:
                if abs(tu0 - bu0) <= corner_tol and abs(tu1 - bu1) <= corner_tol:
                    ul = 0.5 * (tu0 + bu0)
                    ur = 0.5 * (tu1 + bu1)
                    open_u = ur if abs(uc - ul) <= abs(uc - ur) else ul
                    if _has_v_support(tvc, bvc, open_u):
                        _add_u_box(ul, tvc, ur, bvc, vpids + thpids + bhpids)

    return out


def find_crossing_and_hatched_openings(
    prims: list[dict[str, Any]],
    unlabeled_ids: list[int],
    theta0: float,
    env: tuple[float, float, float, float],
    exclude_boxes: list[list[float]] | None = None,
    min_diag_len: float = 18.0,
    max_diag_len: float = 680.0,
    frame_support_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Detect CAD slab/floor/shaft openings (`opening`) EVEN WHEN:
    - outer bounding beams/walls are already labeled, AND/OR
    - diagonals are split in half at the X-intersection or broken by text in the center of the opening!

    1. Virtual-merged X-crossed diagonal pairs: merges collinear diagonal segments across center gaps
       (up to 130px for centered labels), checks crossing near center (t, s in [0.22, 0.78]), verifies
       4 endpoints form a canonical rectangle, and captures both diagonals + unlabeled inner frame lines!
    2. Parallel diagonal-hatch bays: >= 5 parallel non-axis lines uniformly spaced inside env.
    """
    theta1 = (theta0 + 90.0) % 180.0
    excl = exclude_boxes or []

    def _in_excl(cx: float, cy: float) -> bool:
        return any(eb[0] - 4 <= cx <= eb[2] + 4 and eb[1] - 4 <= cy <= eb[3] + 4 for eb in excl)

    # Collect non-axis diagonal segments (down to 3.0 deg off plan axes for very narrow 15:1 shafts!)
    raw_diags = []
    for pid in unlabeled_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (10.0 <= L <= max_diag_len):
            continue
        ang = line_angle_deg(p)
        if angle_diff_deg(ang, theta0) <= 3.0 or angle_diff_deg(ang, theta1) <= 3.0:
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        if _in_excl(cx, cy):
            continue
        raw_diags.append((pid, ang, L))

    # Build BOTH raw individual diagonals (so adjacent openings never get wrongly merged together!)
    # AND virtually merged collinear diagonals (gap <= 90px bridges centered opening text / X-center splits!)
    by_ang_bin: dict[int, list[tuple[int, float, float]]] = collections.defaultdict(list)
    for pid, ang, L in raw_diags:
        by_ang_bin[int(round(ang / 3.0)) % 60].append((pid, ang, L))

    vdiags: list[tuple[list[int], float, float, float, float, float, float, float, float, float, float]] = []
    seen_sig: set[tuple[int, ...]] = set()
    # 1a. Add all raw single-segment diagonals >= min_diag_len first
    for pid, ang, L in raw_diags:
        if L >= min_diag_len:
            p0 = prims[pid]
            x1, y1, x2, y2 = p0["x1"], p0["y1"], p0["x2"], p0["y2"]
            u1, v1 = rotate_point(x1, y1, theta0)
            u2, v2 = rotate_point(x2, y2, theta0)
            sig = (pid,)
            seen_sig.add(sig)
            vdiags.append(([pid], x1, y1, x2, y2, u1, v1, u2, v2, ang, L))

    # 1b. Add virtually merged collinear chains (2+ pieces, gap <= 95px)
    used_raw: set[int] = set()
    for pid, ang, L in sorted(raw_diags, key=lambda x: -x[2]):
        if pid in used_raw:
            continue
        p0 = prims[pid]
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux
        x0, y0 = p0["x1"], p0["y1"]
        b0 = int(round(ang / 3.0)) % 60
        cands = by_ang_bin.get((b0 - 1) % 60, []) + by_ang_bin.get(b0, []) + by_ang_bin.get((b0 + 1) % 60, [])

        col_segs = [(pid, p0["x1"] * ux + p0["y1"] * uy, p0["x2"] * ux + p0["y2"] * uy, ang, L)]
        for qid, qang, qL in cands:
            if qid == pid or qid in used_raw:
                continue
            if angle_diff_deg(ang, qang) > 3.8:
                continue
            q = prims[qid]
            # Use midpoint-to-seed-line AND seed-midpoint-to-q-line perpendicular distance
            # (immune to 1.5-deg lever-arm drift across a 120px centered-text break!)
            qmx, qmy = 0.5 * (q["x1"] + q["x2"]), 0.5 * (q["y1"] + q["y2"])
            pmx, pmy = 0.5 * (p0["x1"] + p0["x2"]), 0.5 * (p0["y1"] + p0["y2"])
            dq_p = abs((qmx - pmx) * nx + (qmy - pmy) * ny)
            qrad = math.radians(qang)
            qnx, qny = -math.sin(qrad), math.cos(qrad)
            dp_q = abs((pmx - qmx) * qnx + (pmy - qmy) * qny)
            if max(dq_p, dp_q) <= 6.5:
                s0 = q["x1"] * ux + q["y1"] * uy
                s1 = q["x2"] * ux + q["y2"] * uy
                col_segs.append((qid, min(s0, s1), max(s0, s1), qang, qL))
        col_segs[0] = (col_segs[0][0], min(col_segs[0][1], col_segs[0][2]), max(col_segs[0][1], col_segs[0][2]), col_segs[0][3], col_segs[0][4])
        col_segs.sort(key=lambda x: x[1])
        seed_pos = next(idx for idx, x in enumerate(col_segs) if x[0] == pid)
        lo = hi = seed_pos
        while lo > 0 and (col_segs[lo][1] - col_segs[lo - 1][2]) <= 115.0 and (col_segs[hi][2] - col_segs[lo - 1][1]) <= max_diag_len:
            lo -= 1
        while hi < len(col_segs) - 1 and (col_segs[hi + 1][1] - col_segs[hi][2]) <= 115.0 and (col_segs[hi + 1][2] - col_segs[lo][1]) <= max_diag_len:
            hi += 1
        ch = col_segs[lo : hi + 1]
        pids = sorted(x[0] for x in ch)
        used_raw.update(pids)
        if len(pids) < 2 or tuple(pids) in seen_sig:
            continue
        ang_m = float(np.mean([x[3] for x in ch]))
        all_pts = []
        for k in pids:
            all_pts.append((prims[k]["x1"], prims[k]["y1"]))
            all_pts.append((prims[k]["x2"], prims[k]["y2"]))
        all_pts.sort(key=lambda pt: pt[0] * ux + pt[1] * uy)
        (x1, y1), (x2, y2) = all_pts[0], all_pts[-1]
        L_tot = math.hypot(x2 - x1, y2 - y1)
        ink_L = sum(x[4] for x in ch)
        if L_tot < min_diag_len or L_tot > max_diag_len or ink_L < 0.35 * L_tot:
            continue
        u1, v1 = rotate_point(x1, y1, theta0)
        u2, v2 = rotate_point(x2, y2, theta0)
        seen_sig.add(tuple(pids))
        vdiags.append((pids, x1, y1, x2, y2, u1, v1, u2, v2, ang_m, L_tot))

    openings: list[dict[str, Any]] = []
    used_vd: set[int] = set()
    used_pids: set[int] = set()

    # 1. Match crossing virtual diagonal pairs (X-cross!), preferring merged/longer valid pairs first
    vdiags.sort(key=lambda x: (-len(x[0]), -x[10]))
    for i in range(len(vdiags)):
        if i in used_vd or any(p in used_pids for p in vdiags[i][0]):
            continue
        pids1, x1, y1, x2, y2, u1, v1, u2, v2, a1, L1 = vdiags[i]
        for j in range(i + 1, len(vdiags)):
            if j in used_vd or any(p in used_pids for p in vdiags[j][0]):
                continue
            pids2, x3, y3, x4, y4, u3, v3, u4, v4, a2, L2 = vdiags[j]
            if set(pids1) & set(pids2):
                continue
            if angle_diff_deg(a1, a2) < 6.0:
                continue
            # Verify opposite slopes relative to canonical plan axes (mirror X!)
            d1_0 = ((a1 - theta0 + 90.0) % 180.0) - 90.0
            d2_0 = ((a2 - theta0 + 90.0) % 180.0) - 90.0
            if d1_0 * d2_0 >= 0.0:
                continue
            if not (0.58 * L1 <= L2 <= 1.72 * L1):
                continue
            if max(x1, x2) < min(x3, x4) or max(x3, x4) < min(x1, x2):
                continue
            if max(y1, y2) < min(y3, y4) or max(y3, y4) < min(y1, y2):
                continue
            dx1, dy1 = x2 - x1, y2 - y1
            dx2, dy2 = x4 - x3, y4 - y3
            denom = dx1 * dy2 - dy1 * dx2
            if abs(denom) < 1e-6:
                continue
            t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
            s = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
            if not (0.20 <= t <= 0.80 and 0.20 <= s <= 0.80):
                continue
            # Verify 4 corners form an axis-aligned rectangle in canonical UV (allows 1 text-truncated
            # diagonal corner when the other 3 corners align cleanly and slopes are near-mirror symmetric!)
            us = sorted([u1, u2, u3, u4])
            vs = sorted([v1, v2, v3, v4])
            u_lo = 0.5 * (us[0] + us[1])
            u_hi = 0.5 * (us[2] + us[3])
            v_lo = 0.5 * (vs[0] + vs[1])
            v_hi = 0.5 * (vs[2] + vs[3])
            w_r = u_hi - u_lo
            h_r = v_hi - v_lo
            tol_u = max(10.0, 0.16 * w_r)
            tol_v = max(10.0, 0.16 * h_r)
            ok_u0 = (us[1] - us[0]) <= tol_u
            ok_u1 = (us[3] - us[2]) <= tol_u
            ok_v0 = (vs[1] - vs[0]) <= tol_v
            ok_v1 = (vs[3] - vs[2]) <= tol_v
            rect_ok = ok_u0 and ok_u1 and ok_v0 and ok_v1
            if not rect_ok and (int(ok_u0) + int(ok_u1) + int(ok_v0) + int(ok_v1) >= 2):
                # Mirror-slope check for 1 text-truncated corner (e.g. stair/escalator text clipping 1 tip)
                if abs(abs(d1_0) - abs(d2_0)) <= 6.5 and max(L1, L2) >= 80.0:
                    if (us[1] - us[0]) <= max(tol_u, 0.28 * w_r) and (us[3] - us[2]) <= max(tol_u, 0.28 * w_r) and (vs[1] - vs[0]) <= max(tol_v, 0.28 * h_r) and (vs[3] - vs[2]) <= max(tol_v, 0.28 * h_r):
                        u_lo, u_hi = us[0], us[3]
                        v_lo, v_hi = vs[0], vs[3]
                        w_r, h_r = u_hi - u_lo, v_hi - v_lo
                        rect_ok = True
            if rect_ok:
                if w_r >= 14.0 and h_r >= 14.0:
                    used_vd.add(i)
                    used_vd.add(j)
                    bx0 = min(x1, x2, x3, x4)
                    by0 = min(y1, y2, y3, y4)
                    bx1 = max(x1, x2, x3, x4)
                    by1 = max(y1, y2, y3, y4)
                    pids = list(pids1) + list(pids2)
                    # Collect unlabeled orthogonal opening border/frame lines (including beam/text-split
                    # segments >= max(8px, 0.14*side)) strictly riding on the 4 box edges, plus any broken
                    # interior diagonal shards matching either X-cross slope!
                    edge_tol = 5.0
                    for qid in unlabeled_ids:
                        if qid in used_pids or qid in pids:
                            continue
                        qp = prims[qid]
                        if qp["type"] != "line" or qp["length"] > max(w_r, h_r) * 1.15:
                            continue
                        qb = qp["bbox"]
                        if qb[0] >= bx0 - 8 and qb[2] <= bx1 + 8 and qb[1] >= by0 - 8 and qb[3] <= by1 + 8:
                            qa = line_angle_deg(qp)
                            qu1, qv1 = rotate_point(qp["x1"], qp["y1"], theta0)
                            qu2, qv2 = rotate_point(qp["x2"], qp["y2"], theta0)
                            if angle_diff_deg(qa, theta0) <= 4.5 and qp["length"] >= max(8.0, 0.14 * w_r):
                                qvm = 0.5 * (qv1 + qv2)
                                if abs(qvm - v_lo) <= edge_tol or abs(qvm - v_hi) <= edge_tol:
                                    pids.append(qid)
                            elif angle_diff_deg(qa, theta1) <= 4.5 and qp["length"] >= max(8.0, 0.14 * h_r):
                                qum = 0.5 * (qu1 + qu2)
                                if abs(qum - u_lo) <= edge_tol or abs(qum - u_hi) <= edge_tol:
                                    pids.append(qid)
                    used_pids.update(pids)
                    openings.append(
                        {
                            "kind": "x_cross",
                            "pids": sorted(set(pids)),
                            "bbox_orig": (bx0, by0, bx1, by1),
                            "w": w_r,
                            "h": h_r,
                            "cx": 0.5 * (bx0 + bx1),
                            "cy": 0.5 * (by0 + by1),
                        }
                    )
                    break

    # 1b. Single-diagonal & bent-V (2-segment chevron) openings inside canonical rectangles (unlabeled OR beam-framed!)
    unlab_set = set(unlabeled_ids)
    rect_pool_ids = sorted(
        (unlab_set - used_pids) | (set(frame_support_ids) if frame_support_ids else set())
    )
    rem_for_rect = [pid for pid in rect_pool_ids if prims[pid]["type"] == "line"]
    rem_vdiags = [vd for idx, vd in enumerate(vdiags) if idx not in used_vd and not any(p in used_pids for p in vd[0])]
    if rem_vdiags:
        cand_rects = find_canonical_rectangles(
            prims, rem_for_rect, theta0=theta0, min_side=15.0, max_side=420.0,
            corner_tol=6.0, max_aspect=16.0, allow_segmented=True, min_seg_len=8.0,
        )
        for rc in cand_rects:
            if not (env[0] <= rc["cx"] <= env[2] and env[1] <= rc["cy"] <= env[3]):
                continue
            if _in_excl(rc["cx"], rc["cy"]):
                continue
            ru0, rv0, ru1, rv1 = rc["bbox_uv"]
            rw, rh = rc["w"], rc["h"]
            diag_expected = math.hypot(rw, rh)
            if diag_expected < max(22.0, min_diag_len):
                continue
            ctol_u = max(7.0, 0.14 * rw)
            ctol_v = max(7.0, 0.14 * rh)
            matched_dpids: list[int] = []
            for dpids, _x1, _y1, _x2, _y2, du1, dv1, du2, dv2, _da, dL in rem_vdiags:
                if any(p in used_pids for p in dpids):
                    continue
                if not (0.72 * diag_expected <= dL <= 1.25 * diag_expected):
                    continue
                c_tl_br = (
                    (abs(du1 - ru0) <= ctol_u and abs(dv1 - rv0) <= ctol_v and abs(du2 - ru1) <= ctol_u and abs(dv2 - rv1) <= ctol_v)
                    or (abs(du2 - ru0) <= ctol_u and abs(dv2 - rv0) <= ctol_v and abs(du1 - ru1) <= ctol_u and abs(dv1 - rv1) <= ctol_v)
                )
                c_tr_bl = (
                    (abs(du1 - ru1) <= ctol_u and abs(dv1 - rv0) <= ctol_v and abs(du2 - ru0) <= ctol_u and abs(dv2 - rv1) <= ctol_v)
                    or (abs(du2 - ru1) <= ctol_u and abs(dv2 - rv0) <= ctol_v and abs(du1 - ru0) <= ctol_u and abs(dv1 - rv1) <= ctol_v)
                )
                if c_tl_br or c_tr_bl:
                    matched_dpids.extend(dpids)
            if matched_dpids:
                # Never overwrite bounding support beams/walls — keep ONLY unlabeled rect edges + diagonals!
                unlab_rect_pids = [p for p in rc["pids"] if p in unlab_set]
                all_op = sorted(set(unlab_rect_pids + matched_dpids))
                used_pids.update(all_op)
                openings.append(
                    {
                        "kind": "rect_diag",
                        "pids": all_op,
                        "bbox_orig": rc["bbox_orig"],
                        "w": rw,
                        "h": rh,
                        "cx": rc["cx"],
                        "cy": rc["cy"],
                    }
                )

    # 1c. Bent-V / L-chevron slab opening markers (2 non-axis diagonals meeting at an interior vertex,
    #     with outer ends landing on opposite corners of an axis-aligned rectangle — standard Chinese CAD 板洞 symbol!)
    rem_vdiags2 = [vd for idx, vd in enumerate(vdiags) if idx not in used_vd and not any(p in used_pids for p in vd[0])]
    used_bv: set[int] = set()
    for i in range(len(rem_vdiags2)):
        if i in used_bv:
            continue
        p1s, ax1, ay1, ax2, ay2, au1, av1, au2, av2, a1, L1 = rem_vdiags2[i]
        if L1 < 65.0:
            continue
        for j in range(i + 1, len(rem_vdiags2)):
            if j in used_bv:
                continue
            p2s, bx1, by1, bx2, by2, bu1, bv1, bu2, bv2, a2, L2 = rem_vdiags2[j]
            if L2 < 65.0 or (set(p1s) & set(p2s)):
                continue
            # One line should be near-horizontal (4..25 deg off theta0) and the other near-vertical (4..25 deg off theta1)
            a_near_h = 3.0 < angle_diff_deg(a1, theta0) <= 28.0
            a_near_v = 3.0 < angle_diff_deg(a1, theta1) <= 28.0
            b_near_h = 3.0 < angle_diff_deg(a2, theta0) <= 28.0
            b_near_v = 3.0 < angle_diff_deg(a2, theta1) <= 28.0
            if not ((a_near_h and b_near_v) or (a_near_v and b_near_h)):
                continue
            # Check if two endpoints meet cleanly at a shared interior bend vertex (within 10px)!
            best_m = None
            for (ea_x, ea_y, oa_x, oa_y) in ((ax1, ay1, ax2, ay2), (ax2, ay2, ax1, ay1)):
                for (eb_x, eb_y, ob_x, ob_y) in ((bx1, by1, bx2, by2), (bx2, by2, bx1, by1)):
                    dm = math.hypot(ea_x - eb_x, ea_y - eb_y)
                    if dm <= 10.0:
                        if best_m is None or dm < best_m[0]:
                            best_m = (dm, 0.5 * (ea_x + eb_x), 0.5 * (ea_y + eb_y), oa_x, oa_y, ob_x, ob_y)
            if best_m is None:
                continue
            _dm, vx, vy, ox1, oy1, ox2, oy2 = best_m
            # Verify outer tips span a real opening bay (80..420px) and interior vertex sits inside their bbox!
            u_v, v_v = rotate_point(vx, vy, theta0)
            u_o1, v_o1 = rotate_point(ox1, oy1, theta0)
            u_o2, v_o2 = rotate_point(ox2, oy2, theta0)
            ulo, uhi = min(u_o1, u_o2, u_v), max(u_o1, u_o2, u_v)
            vlo, vhi = min(v_o1, v_o2, v_v), max(v_o1, v_o2, v_v)
            bw_v, bh_v = uhi - ulo, vhi - vlo
            if 80.0 <= bw_v <= 420.0 and 80.0 <= bh_v <= 420.0 and 0.25 <= (L1 / max(1.0, L2)) <= 4.0:
                # Bend vertex must NOT sit on an extreme outer corner of the diagonal span
                d_diag = math.hypot(u_o2 - u_o1, v_o2 - v_o1)
                if d_diag >= 100.0 and min(math.hypot(u_v - u_o1, v_v - v_o1), math.hypot(u_v - u_o2, v_v - v_o2)) >= 0.25 * d_diag:
                    used_bv.add(i)
                    used_bv.add(j)
                    pids = sorted(set(p1s + p2s))
                    used_pids.update(pids)
                    bx0_, by0_ = min(ax1, ax2, bx1, bx2), min(ay1, ay2, by1, by2)
                    bx1_, by1_ = max(ax1, ax2, bx1, bx2), max(ay1, ay2, by1, by2)
                    openings.append(
                        {
                            "kind": "bent_v",
                            "pids": pids,
                            "bbox_orig": (bx0_, by0_, bx1_, by1_),
                            "w": bw_v,
                            "h": bh_v,
                            "cx": 0.5 * (bx0_ + bx1_),
                            "cy": 0.5 * (by0_ + by1_),
                        }
                    )
                    break

    # 2. Parallel diagonal-hatch groups (>=5 parallel non-axis lines, uniform spacing)
    rem_diag_ids = [
        pid for pid in unlabeled_ids
        if pid not in used_pids and prims[pid]["type"] == "line"
        and 4.5 <= prims[pid]["length"] <= 360.0
        and angle_diff_deg(line_angle_deg(prims[pid]), theta0) > 14.0
        and angle_diff_deg(line_angle_deg(prims[pid]), theta1) > 14.0
        and env[0] <= 0.5 * (prims[pid]["x1"] + prims[pid]["x2"]) <= env[2]
        and env[1] <= 0.5 * (prims[pid]["y1"] + prims[pid]["y2"]) <= env[3]
        and not _in_excl(0.5 * (prims[pid]["x1"] + prims[pid]["x2"]), 0.5 * (prims[pid]["y1"] + prims[pid]["y2"]))
    ]
    if len(rem_diag_ids) >= 5:
        dpairs = find_parallel_line_pairs(prims, rem_diag_ids, min_gap=3.0, max_gap=22.0, min_overlap=4.0, ang_tol_deg=3.0)
        dadj: dict[int, set[int]] = collections.defaultdict(set)
        for a, b, _g, _o in dpairs:
            dadj[a].add(b)
            dadj[b].add(a)
        dvis: set[int] = set()
        for nd in list(dadj.keys()):
            if nd in dvis:
                continue
            comp = []
            q = [nd]
            dvis.add(nd)
            while q:
                u = q.pop()
                comp.append(u)
                for v in dadj[u]:
                    if v not in dvis:
                        dvis.add(v)
                        q.append(v)
            if len(comp) >= 6:
                # Verify true uniform parallel hatch spacing (rejects alternating double-line slanted beams!)
                angs_c = [line_angle_deg(prims[k]) for k in comp]
                ang_rad = math.radians(float(np.median(angs_c)))
                nx_c, ny_c = -math.sin(ang_rad), math.cos(ang_rad)
                rhos = sorted(0.5 * (prims[k]["x1"] + prims[k]["x2"]) * nx_c + 0.5 * (prims[k]["y1"] + prims[k]["y2"]) * ny_c for k in comp)
                gaps = [rhos[idx + 1] - rhos[idx] for idx in range(len(rhos) - 1) if rhos[idx + 1] - rhos[idx] >= 2.0]
                if len(gaps) < 5:
                    continue
                med_g = float(np.median(gaps))
                std_g = float(np.std(gaps))
                if not (2.5 <= med_g <= 18.0 and std_g <= 0.35 * med_g):
                    continue
                xs0 = [prims[k]["bbox"][0] for k in comp]
                ys0 = [prims[k]["bbox"][1] for k in comp]
                xs1 = [prims[k]["bbox"][2] for k in comp]
                ys1 = [prims[k]["bbox"][3] for k in comp]
                bx0, by0, bx1, by1 = min(xs0), min(ys0), max(xs1), max(ys1)
                openings.append(
                    {
                        "kind": "diag_hatch",
                        "pids": sorted(comp),
                        "bbox_orig": (bx0, by0, bx1, by1),
                        "w": bx1 - bx0,
                        "h": by1 - by0,
                        "cx": 0.5 * (bx0 + bx1),
                        "cy": 0.5 * (by0 + by1),
                    }
                )

    return openings


def find_boxed_chevron_openings(
    prims: list[dict[str, Any]],
    unlabeled_ids: list[int],
    frame_ids: list[int],
    theta0: float,
    env: tuple[float, float, float, float],
    exclude_boxes: list[list[float]] | None = None,
    min_units: int = 2,
) -> list[int]:
    """Detect architectural pipe/utility shaft openings marked with a 2-segment bent-V chevron inside a shaft box.

    Strictly requires >= 3 canonical frame sides around the chevron's UV bounding box AND >= `min_units`
    boxed-chevron shafts across the drawing so isolated diagonal fragments never create FP classes.
    """
    theta1 = (theta0 + 90.0) % 180.0
    excl = exclude_boxes or []

    def _in_excl(x: float, y: float) -> bool:
        return any(eb[0] <= x <= eb[2] and eb[1] <= y <= eb[3] for eb in excl)

    diags: list[tuple[int, float, float, float, float, float, float]] = []
    for pid in unlabeled_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (11.0 <= L <= 160.0):
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        if _in_excl(cx, cy):
            continue
        a = line_angle_deg(p)
        if min(angle_diff_deg(a, theta0), angle_diff_deg(a, theta1)) <= 4.0:
            continue
        diags.append((pid, p["x1"], p["y1"], p["x2"], p["y2"], a, L))

    if len(diags) < 2 * min_units:
        return []

    unlab_set = set(unlabeled_ids)
    # Pre-project frame lines once for fast box-side checks
    frame_h: list[tuple[int, float, float, float, float]] = []
    frame_v: list[tuple[int, float, float, float, float]] = []
    for fid in frame_ids:
        fp = prims[fid]
        if fp["type"] != "line":
            continue
        fL = float(fp.get("length", 0.0))
        if not (12.0 <= fL <= 320.0):
            continue
        fa = line_angle_deg(fp)
        fu1, fv1 = rotate_point(fp["x1"], fp["y1"], theta0)
        fu2, fv2 = rotate_point(fp["x2"], fp["y2"], theta0)
        if angle_diff_deg(fa, theta0) <= 3.5:
            frame_h.append((fid, min(fu1, fu2), max(fu1, fu2), 0.5 * (fv1 + fv2), fL))
        elif angle_diff_deg(fa, theta1) <= 3.5:
            frame_v.append((fid, min(fv1, fv2), max(fv1, fv2), 0.5 * (fu1 + fu2), fL))

    units: list[list[int]] = []
    stage_b_cands: list[tuple[int, int, list[int]]] = []
    used_d: set[int] = set()
    for i in range(len(diags)):
        p1, x1, y1, x2, y2, a1, L1 = diags[i]
        if p1 in used_d:
            continue
        for j in range(i + 1, len(diags)):
            p2, x3, y3, x4, y4, a2, L2 = diags[j]
            if p2 in used_d:
                continue
            if not (0.22 <= L1 / max(1.0, L2) <= 4.5):
                continue
            bend = angle_diff_deg(a1, a2)
            if not (15.0 <= bend <= 58.0):
                continue
            best = None
            for ex1, ey1, ox1, oy1 in ((x1, y1, x2, y2), (x2, y2, x1, y1)):
                for ex2, ey2, ox2, oy2 in ((x3, y3, x4, y4), (x4, y4, x3, y3)):
                    dm = math.hypot(ex1 - ex2, ey1 - ey2)
                    if dm <= 5.5:
                        vx1, vy1 = ox1 - ex1, oy1 - ey1
                        vx2, vy2 = ox2 - ex2, oy2 - ey2
                        l1, l2 = math.hypot(vx1, vy1), math.hypot(vx2, vy2)
                        if l1 < 10.0 or l2 < 10.0:
                            continue
                        cos_v = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (l1 * l2)))
                        ang_v = math.degrees(math.acos(cos_v))
                        if 120.0 <= ang_v <= 165.0:
                            if best is None or dm < best[0]:
                                best = (dm, 0.5 * (ex1 + ex2), 0.5 * (ey1 + ey2), ox1, oy1, ox2, oy2)
            if best is None:
                continue
            dm, vx, vy, ox1, oy1, ox2, oy2 = best
            u1, v1 = rotate_point(ox1, oy1, theta0)
            u2, v2 = rotate_point(ox2, oy2, theta0)
            uv, vv = rotate_point(vx, vy, theta0)
            ulo, uhi = min(u1, u2, uv), max(u1, u2, uv)
            vlo, vhi = min(v1, v2, vv), max(v1, v2, vv)
            bw, bh = uhi - ulo, vhi - vlo
            if not (16.0 <= bw <= 220.0 and 16.0 <= bh <= 220.0):
                continue
            sides_hit = [False, False, False, False]
            box_unlab_sides: list[int] = []
            for fid, fa0, fa1, fvm, fL in frame_h:
                if min(fa1, uhi) - max(fa0, ulo) >= 0.65 * bw:
                    if abs(fvm - vlo) <= 6.0:
                        sides_hit[2] = True
                        if fid in unlab_set and fL <= bw * 1.35:
                            box_unlab_sides.append(fid)
                    elif abs(fvm - vhi) <= 6.0:
                        sides_hit[3] = True
                        if fid in unlab_set and fL <= bw * 1.35:
                            box_unlab_sides.append(fid)
            for fid, fa0, fa1, fum, fL in frame_v:
                if min(fa1, vhi) - max(fa0, vlo) >= 0.65 * bh:
                    if abs(fum - ulo) <= 6.0:
                        sides_hit[0] = True
                        if fid in unlab_set and fL <= bh * 1.35:
                            box_unlab_sides.append(fid)
                    elif abs(fum - uhi) <= 6.0:
                        sides_hit[1] = True
                        if fid in unlab_set and fL <= bh * 1.35:
                            box_unlab_sides.append(fid)
            if sum(sides_hit) >= 3:
                used_d.add(p1)
                used_d.add(p2)
                units.append(sorted(set([p1, p2] + box_unlab_sides)))
                break
            if dm <= 3.0 and max(bw, bh) >= 40.0 and ((sides_hit[0] and sides_hit[1]) or (sides_hit[2] and sides_hit[3])):
                stage_b_cands.append((p1, p2, sorted(set([p1, p2] + box_unlab_sides))))

    if len(units) < min_units:
        return []
    # Stage B hysteresis: once >= min_units 3-sided boxed chevrons prove the bent-V opening convention,
    # also recover tight-vertex chevrons flanked by 2 opposite parallel shaft walls (where short caps merged/missed)!
    for p1, p2, pids in stage_b_cands:
        if p1 not in used_d and p2 not in used_d:
            used_d.add(p1)
            used_d.add(p2)
            units.append(pids)
    out: list[int] = []
    for u in units:
        out.extend(u)
    return sorted(set(out))


def find_bent_v_openings(
    prims: list[dict[str, Any]],
    unlabeled_ids: list[int],
    frame_support_ids: set[int] | None,
    theta0: float,
    env: tuple[float, float, float, float],
    exclude_boxes: list[list[float]] | None = None,
    min_framed_units: int = 1,
    allow_unframed_large: bool = False,
    allow_mini_slots: bool = False,
    reclaim_single_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Aspect-ratio-invariant Chinese CAD bent-V (`折线板洞`) opening detector.

    Detects universal 2-segment corner-pocket polylines (A -> V -> B) inside rectangular or curved bays,
    handling every scale from narrow pipe/vent slots (`>=5.5px` width) to large structural floor voids:
    - Bridges collinear leg splits across grid lines / centered text labels.
    - Supports near-axis long legs (`0.4..1.8 deg`) ONLY when paired with a steep corner leg (`>=14 deg`)
      inside a framed canonical rectangle (narrow 8:1+ slots).
    - Collects unlabeled (and optional single-line reclaimable) perimeter edges strictly fitting each
      confirmed opening box, plus shared strip borders across rows of >=2 adjacent miniature slots.
    """
    theta1 = (theta0 + 90.0) % 180.0
    excl = exclude_boxes or []
    unlab_set = set(unlabeled_ids)
    reclaim_set = set(reclaim_single_ids) if reclaim_single_ids else set()
    support_set = set(frame_support_ids) if frame_support_ids else set()

    def _in_excl(x: float, y: float) -> bool:
        return any(eb[0] - 4.0 <= x <= eb[2] + 4.0 and eb[1] - 4.0 <= y <= eb[3] + 4.0 for eb in excl)

    min_leg_len = 4.2 if allow_mini_slots else 8.0
    raw_diags: list[tuple[int, float, float, float]] = []
    near_axis_legs: list[tuple[int, float, float, float]] = []
    for pid in unlabeled_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (min_leg_len <= L <= 680.0):
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        if _in_excl(cx, cy):
            continue
        ang = line_angle_deg(p)
        off_ax = min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1))
        if off_ax > 1.8:
            raw_diags.append((pid, ang, L, off_ax))
        elif allow_mini_slots and 0.45 <= off_ax <= 1.8 and 18.0 <= L <= 360.0:
            near_axis_legs.append((pid, ang, L, off_ax))

    if not raw_diags:
        return []

    by_ang: dict[int, list[tuple[int, float, float]]] = collections.defaultdict(list)
    for pid, ang, L, _ in raw_diags:
        by_ang[int(round(ang / 3.0)) % 60].append((pid, ang, L))

    # Build raw + virtually-merged collinear diagonals + near-axis long legs for narrow slots
    # Tuple: (pids, x1, y1, x2, y2, u1, v1, u2, v2, ang, L, off_ax)
    vdiags: list[tuple[list[int], float, float, float, float, float, float, float, float, float, float, float]] = []
    seen_sig: set[tuple[int, ...]] = set()
    for pid, ang, L, off_ax in raw_diags + near_axis_legs:
        p0 = prims[pid]
        x1, y1, x2, y2 = p0["x1"], p0["y1"], p0["x2"], p0["y2"]
        u1, v1 = rotate_point(x1, y1, theta0)
        u2, v2 = rotate_point(x2, y2, theta0)
        seen_sig.add((pid,))
        vdiags.append(([pid], x1, y1, x2, y2, u1, v1, u2, v2, ang, L, off_ax))

    used_m: set[int] = set()
    for pid, ang, L, off_ax in sorted(raw_diags, key=lambda x: -x[2]):
        if pid in used_m or L < 12.0:
            continue
        p0 = prims[pid]
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux
        b0 = int(round(ang / 3.0)) % 60
        cands_b = by_ang.get((b0 - 1) % 60, []) + by_ang.get(b0, []) + by_ang.get((b0 + 1) % 60, [])
        col = [(pid, p0["x1"] * ux + p0["y1"] * uy, p0["x2"] * ux + p0["y2"] * uy, ang, L)]
        pmx, pmy = 0.5 * (p0["x1"] + p0["x2"]), 0.5 * (p0["y1"] + p0["y2"])
        for qid, qang, qL in cands_b:
            if qid == pid or qid in used_m or qL < 8.0:
                continue
            if angle_diff_deg(ang, qang) > 3.2:
                continue
            q = prims[qid]
            qmx, qmy = 0.5 * (q["x1"] + q["x2"]), 0.5 * (q["y1"] + q["y2"])
            qrad = math.radians(qang)
            dq = abs((qmx - pmx) * nx + (qmy - pmy) * ny)
            dp = abs((pmx - qmx) * (-math.sin(qrad)) + (pmy - qmy) * math.cos(qrad))
            if max(dq, dp) <= 5.5:
                s0 = q["x1"] * ux + q["y1"] * uy
                s1 = q["x2"] * ux + q["y2"] * uy
                col.append((qid, min(s0, s1), max(s0, s1), qang, qL))
        col[0] = (col[0][0], min(col[0][1], col[0][2]), max(col[0][1], col[0][2]), col[0][3], col[0][4])
        col.sort(key=lambda x: x[1])
        sp = next(idx for idx, x in enumerate(col) if x[0] == pid)
        lo = hi = sp
        while lo > 0 and (col[lo][1] - col[lo - 1][2]) <= 95.0 and (col[hi][2] - col[lo - 1][1]) <= 660.0:
            lo -= 1
        while hi < len(col) - 1 and (col[hi + 1][1] - col[hi][2]) <= 95.0 and (col[hi + 1][2] - col[lo][1]) <= 660.0:
            hi += 1
        ch = col[lo : hi + 1]
        pids = sorted(x[0] for x in ch)
        used_m.update(pids)
        if len(pids) < 2 or tuple(pids) in seen_sig:
            continue
        pts_all = [(prims[k]["x1"], prims[k]["y1"]) for k in pids] + [(prims[k]["x2"], prims[k]["y2"]) for k in pids]
        pts_all.sort(key=lambda pt: pt[0] * ux + pt[1] * uy)
        (x1, y1), (x2, y2) = pts_all[0], pts_all[-1]
        L_tot = math.hypot(x2 - x1, y2 - y1)
        if L_tot < 20.0 or sum(x[4] for x in ch) < 0.42 * L_tot:
            continue
        ang_m = float(np.mean([x[3] for x in ch]))
        off_m = min(angle_diff_deg(ang_m, theta0), angle_diff_deg(ang_m, theta1))
        u1, v1 = rotate_point(x1, y1, theta0)
        u2, v2 = rotate_point(x2, y2, theta0)
        seen_sig.add(tuple(pids))
        vdiags.append((pids, x1, y1, x2, y2, u1, v1, u2, v2, ang_m, L_tot, off_m))

    # Index canonical axis frame lines (unlabeled + frame_support + reclaimable single lines)
    all_frame = unlab_set | support_set | reclaim_set
    frame_h: list[tuple[int, float, float, float, float, bool]] = []
    frame_v: list[tuple[int, float, float, float, float, bool]] = []
    for fid in all_frame:
        fp = prims[fid]
        if fp["type"] != "line" or fp["length"] < 5.0:
            continue
        fa = line_angle_deg(fp)
        fu1, fv1 = rotate_point(fp["x1"], fp["y1"], theta0)
        fu2, fv2 = rotate_point(fp["x2"], fp["y2"], theta0)
        can_claim = (fid in unlab_set) or (fid in reclaim_set)
        if angle_diff_deg(fa, theta0) <= 3.0:
            frame_h.append((fid, min(fu1, fu2), max(fu1, fu2), 0.5 * (fv1 + fv2), float(fp["length"]), can_claim))
        elif angle_diff_deg(fa, theta1) <= 3.0:
            frame_v.append((fid, min(fv1, fv2), max(fv1, fv2), 0.5 * (fu1 + fu2), float(fp["length"]), can_claim))

    # Quick index of arcs/circles inside env so miniature slots never false-trigger on curved fixtures!
    curved_pts = [
        (0.5 * (p["bbox"][0] + p["bbox"][2]), 0.5 * (p["bbox"][1] + p["bbox"][3]))
        for p in prims
        if p["type"] in ("arc", "circle") and float(p.get("r", 0.0)) <= 45.0
    ]

    def _union_len(ivs: list[tuple[float, float]]) -> float:
        if not ivs:
            return 0.0
        ivs_s = sorted(ivs)
        tot = 0.0
        c0, c1 = ivs_s[0]
        for a0, a1 in ivs_s[1:]:
            if a0 <= c1 + 4.0:
                c1 = max(c1, a1)
            else:
                tot += c1 - c0
                c0, c1 = a0, a1
        return tot + (c1 - c0)

    vdiags.sort(key=lambda x: (-len(x[0]), -x[10]))
    openings: list[dict[str, Any]] = []
    used_p: set[int] = set()
    min_dim_allowed = 4.2 if allow_mini_slots else 12.0
    min_long_allowed = 10.5 if allow_mini_slots else 16.0

    for i in range(len(vdiags)):
        p1s, ax1, ay1, ax2, ay2, au1, av1, au2, av2, a1, L1, off1 = vdiags[i]
        if any(p in used_p for p in p1s):
            continue
        for j in range(i + 1, len(vdiags)):
            p2s, bx1, by1, bx2, by2, bu1, bv1, bu2, bv2, a2, L2, off2 = vdiags[j]
            if any(p in used_p for p in p2s) or (set(p1s) & set(p2s)):
                continue
            # If one leg is near-axis (<=1.8 deg), require the other leg to be clearly slanted (>=14 deg)!
            if off1 <= 1.8 and off2 < 14.0:
                continue
            if off2 <= 1.8 and off1 < 14.0:
                continue
            pad_bb = 72.0 if min(L1, L2) >= 100.0 else (44.0 if min(L1, L2) >= 32.0 else 12.0)
            if max(ax1, ax2) + pad_bb < min(bx1, bx2) or max(bx1, bx2) + pad_bb < min(ax1, ax2):
                continue
            if max(ay1, ay2) + pad_bb < min(by1, by2) or max(by1, by2) + pad_bb < min(ay1, ay2):
                continue
            bend = angle_diff_deg(a1, a2)
            if not (13.0 <= bend <= 108.0):
                continue
            max_dm = 10.0 if min(L1, L2) >= 50.0 else (6.0 if min(L1, L2) >= 16.0 else 3.6)
            best = None
            for ex1, ey1, ox1, oy1 in ((ax1, ay1, ax2, ay2), (ax2, ay2, ax1, ay1)):
                for ex2, ey2, ox2, oy2 in ((bx1, by1, bx2, by2), (bx2, by2, bx1, by1)):
                    dm = math.hypot(ex1 - ex2, ey1 - ey2)
                    if dm <= max_dm:
                        if best is None or dm < best[0]:
                            best = (dm, 0.5 * (ex1 + ex2), 0.5 * (ey1 + ey2), ox1, oy1, ox2, oy2)
            # Ray-intersection fallback for long bent-V legs whose bend vertex was clipped by crossing grid/text!
            if best is None and min(L1, L2) >= 32.0:
                dx1_, dy1_ = ax2 - ax1, ay2 - ay1
                dx2_, dy2_ = bx2 - bx1, by2 - by1
                den = dx1_ * dy2_ - dy1_ * dx2_
                if abs(den) > 1e-6:
                    t1_i = ((bx1 - ax1) * dy2_ - (by1 - ay1) * dx2_) / den
                    t2_i = ((bx1 - ax1) * dy1_ - (by1 - ay1) * dx1_) / den
                    ivx = ax1 + t1_i * dx1_
                    ivy = ay1 + t1_i * dy1_
                    # Intersection must lie near ONE endpoint of seg1 and ONE endpoint of seg2 (not middle crossing!)
                    d1a = math.hypot(ivx - ax1, ivy - ay1)
                    d1b = math.hypot(ivx - ax2, ivy - ay2)
                    d2a = math.hypot(ivx - bx1, ivy - by1)
                    d2b = math.hypot(ivx - bx2, ivy - by2)
                    g1, (ox1, oy1) = (d1a, (ax2, ay2)) if d1a <= d1b else (d1b, (ax1, ay1))
                    g2, (ox2, oy2) = (d2a, (bx2, by2)) if d2a <= d2b else (d2b, (bx1, by1))
                    max_ray_g = min(68.0, 0.42 * min(L1, L2))
                    if max(g1, g2) <= max_ray_g and (-0.34 <= t1_i <= 1.34) and (-0.34 <= t2_i <= 1.34):
                        if not (0.12 <= t1_i <= 0.88 and 0.12 <= t2_i <= 0.88):
                            best = (max(g1, g2), ivx, ivy, ox1, oy1, ox2, oy2)
            if best is None:
                continue
            _dm, vx, vy, ox1, oy1, ox2, oy2 = best
            u1, v1 = rotate_point(ox1, oy1, theta0)
            u2, v2 = rotate_point(ox2, oy2, theta0)
            uv, vv = rotate_point(vx, vy, theta0)
            ulo, uhi = min(u1, u2), max(u1, u2)
            vlo, vhi = min(v1, v2), max(v1, v2)
            bw, bh = uhi - ulo, vhi - vlo
            if not (min_dim_allowed <= bw <= 640.0 and min_dim_allowed <= bh <= 640.0):
                continue
            if max(bw, bh) < min_long_allowed:
                continue
            if not (ulo - 2.5 <= uv <= uhi + 2.5 and vlo - 2.5 <= vv <= vhi + 2.5):
                continue
            vx1, vy1 = ox1 - vx, oy1 - vy
            vx2, vy2 = ox2 - vx, oy2 - vy
            l1, l2 = math.hypot(vx1, vy1), math.hypot(vx2, vy2)
            if l1 < min_leg_len or l2 < min_leg_len:
                continue
            ang_v = math.degrees(math.acos(max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (l1 * l2)))))
            if not (74.0 <= ang_v <= 167.0):
                continue

            # Aspect-invariant corner-pocket check in normalized box coords
            du1, dv1 = abs(u1 - uv) / bw, abs(v1 - vv) / bh
            du2, dv2 = abs(u2 - uv) / bw, abs(v2 - vv) / bh
            pocket_a = (0.50 <= du1 <= 0.99 and 0.02 <= dv1 <= 0.46 and 0.50 <= dv2 <= 0.99 and 0.02 <= du2 <= 0.46)
            pocket_b = (0.50 <= dv1 <= 0.99 and 0.02 <= du1 <= 0.46 and 0.50 <= du2 <= 0.99 and 0.02 <= dv2 <= 0.46)
            if not (pocket_a or pocket_b):
                continue

            # Reject miniature candidates sitting on small curved sanitary/furniture fixtures
            bx0_o = min(ax1, ax2, bx1, bx2)
            by0_o = min(ay1, ay2, by1, by2)
            bx1_o = max(ax1, ax2, bx1, bx2)
            by1_o = max(ay1, ay2, by1, by2)
            if max(bw, bh) <= 65.0 and any(bx0_o - 2 <= cx <= bx1_o + 2 and by0_o - 2 <= cy <= by1_o + 2 for cx, cy in curved_pts):
                continue

            side_tol_u = max(4.2, min(9.5, 0.16 * bw))
            side_tol_v = max(4.2, min(9.5, 0.16 * bh))
            cov_t: list[tuple[float, float]] = []
            cov_b: list[tuple[float, float]] = []
            cov_l: list[tuple[float, float]] = []
            cov_r: list[tuple[float, float]] = []
            border_pids: list[int] = []
            for fid, fa0, fa1, fvm, fL, can_claim in frame_h:
                ov0, ov1 = max(fa0, ulo), min(fa1, uhi)
                if ov1 - ov0 >= max(3.5, 0.12 * bw):
                    if abs(fvm - vlo) <= side_tol_v:
                        cov_t.append((ov0, ov1))
                        if can_claim and fa0 >= ulo - 8.0 and fa1 <= uhi + 8.0 and fL <= bw * 1.18:
                            border_pids.append(fid)
                    elif abs(fvm - vhi) <= side_tol_v:
                        cov_b.append((ov0, ov1))
                        if can_claim and fa0 >= ulo - 8.0 and fa1 <= uhi + 8.0 and fL <= bw * 1.18:
                            border_pids.append(fid)
            for fid, fa0, fa1, fum, fL, can_claim in frame_v:
                ov0, ov1 = max(fa0, vlo), min(fa1, vhi)
                if ov1 - ov0 >= max(3.5, 0.12 * bh):
                    if abs(fum - ulo) <= side_tol_u:
                        cov_l.append((ov0, ov1))
                        if can_claim and fa0 >= vlo - 8.0 and fa1 <= vhi + 8.0 and fL <= bh * 1.18:
                            border_pids.append(fid)
                    elif abs(fum - uhi) <= side_tol_u:
                        cov_r.append((ov0, ov1))
                        if can_claim and fa0 >= vlo - 8.0 and fa1 <= vhi + 8.0 and fL <= bh * 1.18:
                            border_pids.append(fid)

            s_t = _union_len(cov_t) >= 0.60 * bw
            s_b = _union_len(cov_b) >= 0.60 * bw
            s_l = _union_len(cov_l) >= 0.60 * bh
            s_r = _union_len(cov_r) >= 0.60 * bh
            n_sides = int(s_t) + int(s_b) + int(s_l) + int(s_r)

            ok = False
            long_both = (s_t and s_b) if bw >= bh else (s_l and s_r)
            if min(bw, bh) < 16.0:
                # Miniature bent-V slot: require both long sides AND >=1 short side (3-4 sides)
                if n_sides >= 3 and long_both and max(bw, bh) >= 16.0:
                    ok = True
            elif n_sides == 4:
                ok = True
            elif n_sides >= 3 and max(bw, bh) >= 24.0:
                ok = True
            elif n_sides >= 2 and (
                min(bw, bh) >= 75.0
                or (allow_mini_slots and long_both and max(bw, bh) >= 60.0)
                or (allow_mini_slots and min(bw, bh) >= 32.0 and max(bw, bh) >= 95.0)
            ):
                ok = True
            elif allow_unframed_large and min(bw, bh) >= 120.0 and min(L1, L2) >= 90.0:
                ok = True
            if not ok:
                continue

            pids_all = sorted(set(p1s + p2s + border_pids))
            used_p.update(p1s)
            used_p.update(p2s)
            openings.append(
                {
                    "kind": "bent_v",
                    "pids": pids_all,
                    "diag_pids": sorted(set(p1s + p2s)),
                    "bbox_orig": (bx0_o, by0_o, bx1_o, by1_o),
                    "bbox_uv": (ulo, vlo, uhi, vhi),
                    "w": bw,
                    "h": bh,
                    "cx": 0.5 * (bx0_o + bx1_o),
                    "cy": 0.5 * (by0_o + by1_o),
                    "n_sides": n_sides,
                }
            )
            break

    if len(openings) < min_framed_units:
        return []

    # Merge rows/columns of >=2 adjacent miniature bent-V slots (same thin strip band) so their
    # shared continuous top/bottom (or left/right) unlabeled strip rails are also collected!
    if allow_mini_slots and len(openings) >= 2:
        mini_ops = [op for op in openings if min(op["w"], op["h"]) <= 28.0 and max(op["w"], op["h"]) <= 95.0]
        if len(mini_ops) >= 2:
            # Horizontal strips (same vlo/vhi band)
            h_groups: list[list[dict[str, Any]]] = []
            for op in sorted(mini_ops, key=lambda o: o["bbox_uv"][0]):
                u0, v0, u1, v1 = op["bbox_uv"]
                if (u1 - u0) < (v1 - v0):
                    continue
                placed = False
                for grp in h_groups:
                    gv0 = float(np.median([g["bbox_uv"][1] for g in grp]))
                    gv1 = float(np.median([g["bbox_uv"][3] for g in grp]))
                    gu1_max = max(g["bbox_uv"][2] for g in grp)
                    if abs(v0 - gv0) <= 5.0 and abs(v1 - gv1) <= 5.0 and u0 <= gu1_max + 26.0:
                        grp.append(op)
                        placed = True
                        break
                if not placed:
                    h_groups.append([op])
            for grp in h_groups:
                if len(grp) < 2:
                    continue
                su0 = min(g["bbox_uv"][0] for g in grp)
                su1 = max(g["bbox_uv"][2] for g in grp)
                sv0 = float(np.median([g["bbox_uv"][1] for g in grp]))
                sv1 = float(np.median([g["bbox_uv"][3] for g in grp]))
                sw = su1 - su0
                extra: list[int] = []
                for fid, fa0, fa1, fvm, fL, can_claim in frame_h:
                    if can_claim and fL <= sw * 1.12 and fa0 >= su0 - 8.0 and fa1 <= su1 + 8.0:
                        if abs(fvm - sv0) <= 4.5 or abs(fvm - sv1) <= 4.5:
                            extra.append(fid)
                if extra:
                    grp[0]["pids"] = sorted(set(grp[0]["pids"] + extra))

            # Vertical strips (same ulo/uhi band)
            v_groups: list[list[dict[str, Any]]] = []
            for op in sorted(mini_ops, key=lambda o: o["bbox_uv"][1]):
                u0, v0, u1, v1 = op["bbox_uv"]
                if (v1 - v0) < (u1 - u0):
                    continue
                placed = False
                for grp in v_groups:
                    gu0 = float(np.median([g["bbox_uv"][0] for g in grp]))
                    gu1 = float(np.median([g["bbox_uv"][2] for g in grp]))
                    gv1_max = max(g["bbox_uv"][3] for g in grp)
                    if abs(u0 - gu0) <= 5.0 and abs(u1 - gu1) <= 5.0 and v0 <= gv1_max + 26.0:
                        grp.append(op)
                        placed = True
                        break
                if not placed:
                    v_groups.append([op])
            for grp in v_groups:
                if len(grp) < 2:
                    continue
                sv0 = min(g["bbox_uv"][1] for g in grp)
                sv1 = max(g["bbox_uv"][3] for g in grp)
                su0 = float(np.median([g["bbox_uv"][0] for g in grp]))
                su1 = float(np.median([g["bbox_uv"][2] for g in grp]))
                sh = sv1 - sv0
                extra = []
                for fid, fa0, fa1, fum, fL, can_claim in frame_v:
                    if can_claim and fL <= sh * 1.12 and fa0 >= sv0 - 8.0 and fa1 <= sv1 + 8.0:
                        if abs(fum - su0) <= 4.5 or abs(fum - su1) <= 4.5:
                            extra.append(fid)
                if extra:
                    grp[0]["pids"] = sorted(set(grp[0]["pids"] + extra))

    return openings


def find_slotted_opening_strips(
    prims: list[dict[str, Any]],
    unlabeled_ids: list[int],
    all_line_ids: list[int],
    theta0: float,
    env: tuple[float, float, float, float],
) -> list[dict[str, Any]]:
    """Detect continuous slotted/compartmentalized structural opening strips (`|⟋|⟋|⟋|⟋|`).

    In structural framing plans, narrow slab-edge / shaft / duct opening corridors are drawn as a
    continuous parallel-rail strip partitioned by repeated short orthogonal cross-bars (`7..45px`)
    into rectangular compartments, each marked with an interior diagonal slash or bent-V polyline.
    Strictly requires >= 3 slashed compartments bounded by a parallel rail covering >= 55% of the
    strip span (zero false triggers on stairs, beam stirrups, or truss frames).
    """
    theta1 = (theta0 + 90.0) % 180.0
    unlab_set = set(unlabeled_ids)

    diags: list[tuple[int, float, float, float, float, float, float]] = []
    for pid in unlabeled_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (3.0 <= L <= 55.0):
            continue
        ang = line_angle_deg(p)
        if min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1)) < 10.0:
            continue
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        diags.append((pid, 0.5 * (u1 + u2), 0.5 * (v1 + v2), min(u1, u2), max(u1, u2), min(v1, v2), max(v1, v2)))

    if len(diags) < 3:
        return []

    rails_h: list[tuple[int, float, float, float, float]] = []
    rails_v: list[tuple[int, float, float, float, float]] = []
    for pid in all_line_ids:
        p = prims[pid]
        if p["type"] != "line" or float(p.get("length", 0.0)) < 12.0:
            continue
        ang = line_angle_deg(p)
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= 3.5:
            rails_h.append((pid, min(u1, u2), max(u1, u2), 0.5 * (v1 + v2), float(p["length"])))
        elif angle_diff_deg(ang, theta1) <= 3.5:
            rails_v.append((pid, min(v1, v2), max(v1, v2), 0.5 * (u1 + u2), float(p["length"])))

    primary_strips: list[dict[str, Any]] = []
    stage_b_cands: list[tuple[bool, float, float, dict[str, Any]]] = []
    claimed_pids: set[int] = set()

    for is_horiz in (True, False):
        bar_ang = theta1 if is_horiz else theta0
        rails_pool = rails_h if is_horiz else rails_v
        bars: list[tuple[int, float, float, float, float]] = []
        for pid in unlabeled_ids:
            p = prims[pid]
            if p["type"] != "line":
                continue
            L = float(p.get("length", 0.0))
            if not (7.0 <= L <= 45.0):
                continue
            if angle_diff_deg(line_angle_deg(p), bar_ang) > 4.0:
                continue
            cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
            if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
                continue
            u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
            u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
            if is_horiz:
                bars.append((pid, 0.5 * (u1 + u2), min(v1, v2), max(v1, v2), L))
            else:
                bars.append((pid, 0.5 * (v1 + v2), min(u1, u2), max(u1, u2), L))

        used_b = [False] * len(bars)
        order = sorted(range(len(bars)), key=lambda idx: -bars[idx][4])
        for i in order:
            if used_b[i]:
                continue
            _, _, c0, c1, _L0 = bars[i]
            band = [j for j in range(len(bars)) if not used_b[j] and abs(bars[j][2] - c0) <= 5.0 and abs(bars[j][3] - c1) <= 5.5]
            if len(band) < 3:
                continue
            band.sort(key=lambda idx: bars[idx][1])
            runs: list[list[int]] = [[band[0]]]
            for idx in band[1:]:
                if bars[idx][1] - bars[runs[-1][-1]][1] <= 55.0:
                    runs[-1].append(idx)
                else:
                    runs.append([idx])
            for run in runs:
                if len(run) < 3:
                    continue
                cols: list[list[tuple[int, float, float, float, float]]] = [[bars[run[0]]]]
                for idx in run[1:]:
                    if bars[idx][1] - cols[-1][-1][1] <= 6.5:
                        cols[-1].append(bars[idx])
                    else:
                        cols.append([bars[idx]])
                if len(cols) < 3:
                    continue
                col_pos = [float(np.mean([b[1] for b in col])) for col in cols]
                band_c0 = float(np.median([b[2] for col in cols for b in col]))
                band_c1 = float(np.median([b[3] for col in cols for b in col]))
                band_h = band_c1 - band_c0
                p_start, p_end = col_pos[0], col_pos[-1]
                strip_len = p_end - p_start
                if strip_len < 24.0:
                    continue
                cov_top, cov_bot = 0.0, 0.0
                for _rid, rp0, rp1, rc, _rL in rails_pool:
                    ov = max(0.0, min(rp1, p_end + 4.0) - max(rp0, p_start - 4.0))
                    if ov <= 0.0:
                        continue
                    if abs(rc - band_c0) <= 4.0:
                        cov_top += ov
                    if abs(rc - band_c1) <= 4.0:
                        cov_bot += ov
                if max(cov_top, cov_bot) < 0.55 * strip_len:
                    continue
                slashed_cells = 0
                cell_diag_ids: set[int] = set()
                for k in range(len(col_pos) - 1):
                    p_lo, p_hi = col_pos[k], col_pos[k + 1]
                    cw = p_hi - p_lo
                    if not (5.0 <= cw <= 55.0):
                        continue
                    hits_k: list[int] = []
                    for did, du, dv, du0, du1, dv0, dv1 in diags:
                        dp, dc = (du, dv) if is_horiz else (dv, du)
                        dp0, dp1, dc0, dc1 = (du0, du1, dv0, dv1) if is_horiz else (dv0, dv1, du0, du1)
                        if p_lo - 2.5 <= dp <= p_hi + 2.5 and band_c0 - 3.0 <= dc <= band_c1 + 3.0:
                            if (dp1 - dp0) <= cw + 6.0 and (dc1 - dc0) <= band_h + 6.0:
                                hits_k.append(did)
                    if hits_k:
                        slashed_cells += 1
                        cell_diag_ids.update(hits_k)
                n_cells = len(col_pos) - 1
                is_primary = (slashed_cells >= 3 and slashed_cells >= 0.55 * n_cells)
                is_stage_b = (n_cells == 2 and slashed_cells == 2 and max(cov_top, cov_bot) >= 0.70 * strip_len)
                if not (is_primary or is_stage_b):
                    continue
                bar_ids = {bars[idx][0] for idx in run}
                rail_ids: set[int] = set()
                for rid, rp0, rp1, rc, rL in rails_pool:
                    if rid not in unlab_set:
                        continue
                    if rL <= strip_len + 45.0 and rp0 >= p_start - 32.0 and rp1 <= p_end + 32.0:
                        if abs(rc - band_c0) <= 4.0 or abs(rc - band_c1) <= 4.0:
                            rail_ids.add(rid)
                all_ids = sorted(bar_ids | cell_diag_ids | rail_ids)
                bx0 = min(prims[k]["bbox"][0] for k in all_ids)
                by0 = min(prims[k]["bbox"][1] for k in all_ids)
                bx1 = max(prims[k]["bbox"][2] for k in all_ids)
                by1 = max(prims[k]["bbox"][3] for k in all_ids)
                rec = {
                    "kind": "slotted_strip",
                    "pids": all_ids,
                    "bbox_orig": (bx0, by0, bx1, by1),
                    "w": bx1 - bx0,
                    "h": by1 - by0,
                    "cx": 0.5 * (bx0 + bx1),
                    "cy": 0.5 * (by0 + by1),
                    "_is_horiz": is_horiz,
                    "_c0": band_c0,
                    "_c1": band_c1,
                }
                if is_primary:
                    for idx in run:
                        used_b[idx] = True
                    claimed_pids.update(all_ids)
                    primary_strips.append(rec)
                else:
                    stage_b_cands.append((is_horiz, band_c0, band_c1, rec))

    if not primary_strips:
        return []
    out = list(primary_strips)
    for is_h, c0, c1, rec in stage_b_cands:
        if any(p in claimed_pids for p in rec["pids"]):
            continue
        if any(ps["_is_horiz"] == is_h and abs(ps["_c0"] - c0) <= 8.0 and abs(ps["_c1"] - c1) <= 8.0 for ps in primary_strips):
            claimed_pids.update(rec["pids"])
            out.append(rec)
    return out


def find_framed_corner_slash_openings(
    prims: list[dict[str, Any]],
    unlabeled_ids: list[int],
    frame_support_ids: set[int],
    theta0: float,
    env: tuple[float, float, float, float],
    reclaim_single_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Stage-B hysteresis detector for structural openings whose 2nd bent-V leg merged with a rail or was text-clipped.

    ONLY call on structural drawings that ALREADY have confirmed `x_cross` or `bent_v` openings!
    Finds canonical closed rectangles (`10..260px`) containing an interior unlabeled corner-anchored
    diagonal slash (`>=6px`, `>=6 deg` off axis, NO arcs/circles inside), plus rows of repeating
    miniature compartments along narrow opening strips (`h or w in [6..26px]`).
    """
    theta1 = (theta0 + 90.0) % 180.0
    unlab_set = set(unlabeled_ids)
    reclaim_set = set(reclaim_single_ids) if reclaim_single_ids else set()
    pool_rect = sorted(unlab_set | set(frame_support_ids) | reclaim_set)
    line_rect_pool = [pid for pid in pool_rect if prims[pid]["type"] == "line"]
    if len(line_rect_pool) < 4:
        return []

    rects = find_canonical_rectangles(
        prims, line_rect_pool, theta0=theta0, min_side=8.0, max_side=360.0,
        corner_tol=5.5, max_aspect=18.0, allow_segmented=True, min_seg_len=6.0,
    )
    if not rects:
        return []

    diags = []
    for pid in unlabeled_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (6.0 <= L <= 380.0):
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        ang = line_angle_deg(p)
        off_ax = min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1))
        if off_ax < 2.0:
            continue
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        diags.append((pid, u1, v1, u2, v2, 0.5 * (u1 + u2), 0.5 * (v1 + v2), L, off_ax))

    if not diags:
        return []

    curved_pts = [
        (0.5 * (p["bbox"][0] + p["bbox"][2]), 0.5 * (p["bbox"][1] + p["bbox"][3]))
        for p in prims
        if p["type"] in ("arc", "circle") and float(p.get("r", 0.0)) <= 50.0
    ]

    # Sort smallest rectangles first so inner openings claim their own diagonals before outer bay frames
    rects.sort(key=lambda r: r["w"] * r["h"])
    out: list[dict[str, Any]] = []
    used_d: set[int] = set()
    for rc in rects:
        if not (env[0] <= rc["cx"] <= env[2] and env[1] <= rc["cy"] <= env[3]):
            continue
        rw, rh = rc["w"], rc["h"]
        if max(rw, rh) < 15.0:
            continue
        u0, v0, u1, v1 = rc["bbox_uv"]
        bx0, by0, bx1, by1 = rc["bbox_orig"]
        if any(bx0 - 2 <= cx <= bx1 + 2 and by0 - 2 <= cy <= by1 + 2 for cx, cy in curved_pts):
            continue
        corners = ((u0, v0), (u1, v0), (u0, v1), (u1, v1))
        ctol = max(5.0, min(14.0, 0.25 * min(rw, rh)))
        hit_diags: list[int] = []
        for dpid, du1, dv1, du2, dv2, dum, dvm, dL, doff in diags:
            if dpid in used_d:
                continue
            if not (u0 - 3.5 <= dum <= u1 + 3.5 and v0 - 3.5 <= dvm <= v1 + 3.5):
                continue
            if not (u0 - 4.5 <= min(du1, du2) and max(du1, du2) <= u1 + 4.5 and v0 - 4.5 <= min(dv1, dv2) and max(dv1, dv2) <= v1 + 4.5):
                continue
            if doff < 6.0:
                # Shallow long bent-V leg inside a flat/tall slot: must span >= 55% of the slot's long side!
                if dL < 0.55 * max(rw, rh) or max(rw, rh) / max(1.0, min(rw, rh)) < 1.8:
                    continue
            else:
                if dL < 0.35 * min(rw, rh) or dL > 1.15 * math.hypot(rw, rh):
                    continue
            # Require at least ONE endpoint anchored near a rectangle corner!
            d_c1 = min(math.hypot(du1 - cu, dv1 - cv) for cu, cv in corners)
            d_c2 = min(math.hypot(du2 - cu, dv2 - cv) for cu, cv in corners)
            if min(d_c1, d_c2) <= ctol:
                hit_diags.append(dpid)
        if not hit_diags:
            continue
        # Only claim unlabeled or reclaimable border sides (never overwrite concrete_beam or grid!)
        claim_borders = [
            pid for pid in rc["pids"]
            if (pid in unlab_set or pid in reclaim_set) and prims[pid]["length"] <= max(rw, rh) * 1.18
        ]
        used_d.update(hit_diags)
        out.append(
            {
                "kind": "framed_slash",
                "pids": sorted(set(hit_diags + claim_borders)),
                "bbox_orig": rc["bbox_orig"],
                "bbox_uv": rc["bbox_uv"],
                "w": rw,
                "h": rh,
                "cx": rc["cx"],
                "cy": rc["cy"],
            }
        )
    return out


def find_hooked_slab_rebar(
    prims: list[dict[str, Any]],
    unlabeled_ids: list[int],
    theta0: float,
    env: tuple[float, float, float, float],
) -> set[int]:
    r"""Detect universal CAD slab reinforcement bars:
    - U-hooked (`\_________/`, same-side symmetric hooks)
    - Z-hooked / 135-deg barb (`/__/` or `\__\`, opposite-side parallel inward hooks, e.g. 15..55 deg!)
    Main bar (40..360px) along plan axes with two short hooks (4..26px) near BOTH endpoints
    (tolerates up to 10px acute-junction skeletonization trim along the bar!).
    """
    theta1 = (theta0 + 90.0) % 180.0
    hooks = []
    bars = []
    for pid in unlabeled_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        ang = line_angle_deg(p)
        if 4.0 <= L <= 26.0:
            hooks.append((pid, p["x1"], p["y1"], p["x2"], p["y2"], ang, L))
        if 40.0 <= L <= 360.0 and (angle_diff_deg(ang, theta0) <= 3.0 or angle_diff_deg(ang, theta1) <= 3.0):
            bars.append((pid, p["x1"], p["y1"], p["x2"], p["y2"], ang, L))

    if len(bars) < 3 or len(hooks) < 4:
        return set()

    # Spatial index of hooks by endpoint
    cell = 26.0
    hgrid: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for idx, (_pid, x1, y1, x2, y2, _ang, _L) in enumerate(hooks):
        for gx, gy in {(int(x1 // cell), int(y1 // cell)), (int(x2 // cell), int(y2 // cell))}:
            hgrid[(gx, gy)].append(idx)

    found_units: list[tuple[list[int], float, float, float]] = []  # (pids, bar_len, barb_len, barb_da)
    one_barb_cands: list[tuple[int, int, float, float, float]] = []  # (bpid, hpid, bar_len, barb_len, barb_da)
    for bpid, bx1, by1, bx2, by2, bang, bL in bars:
        ux, uy = (bx2 - bx1) / bL, (by2 - by1) / bL
        nx, ny = -uy, ux

        def _find_hook(ex: float, ey: float, in_sign: float):
            """in_sign = +1 for (bx1,by1) (inward is +u), -1 for (bx2,by2) (inward is -u)."""
            gx, gy = int(ex // cell), int(ey // cell)
            best = None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for hidx in hgrid.get((gx + dx, gy + dy), ()):
                        hpid, hx1, hy1, hx2, hy2, hang, hL = hooks[hidx]
                        if hpid == bpid:
                            continue
                        da = angle_diff_deg(hang, bang)
                        # Strictly angled barbs (8..62 deg) — NEVER 90-deg orthogonal wall/column end-caps!
                        if not (8.0 <= da <= 62.0):
                            continue
                        d1 = math.hypot(hx1 - ex, hy1 - ey)
                        d2 = math.hypot(hx2 - ex, hy2 - ey)
                        dmin = min(d1, d2)
                        if dmin > 10.5:
                            continue
                        rx, ry, tx, ty = (hx1, hy1, hx2, hy2) if d1 <= d2 else (hx2, hy2, hx1, hy1)
                        r_perp = abs((rx - ex) * nx + (ry - ey) * ny)
                        r_along = ((rx - ex) * ux + (ry - ey) * uy) * in_sign
                        if dmin > 4.5:
                            if not (r_perp <= 4.5 and -2.5 <= r_along <= 10.5):
                                continue
                        side = (tx - ex) * nx + (ty - ey) * ny
                        inward = ((tx - rx) * ux + (ty - ry) * uy) * in_sign
                        if abs(side) < 0.7:
                            continue
                        if best is None or dmin < best[0]:
                            best = (dmin, hpid, side, hL, da, hang, inward)
            return best

        h1 = _find_hook(bx1, by1, +1.0)
        h2 = _find_hook(bx2, by2, -1.0)
        if h1 is not None and h2 is not None and h2[1] != h1[1]:
            len_ok = 0.45 * h1[3] <= h2[3] <= 2.20 * h1[3]
            u_ok = h1[2] * h2[2] > 0 and len_ok and abs(h1[4] - h2[4]) <= 22.0
            z_ok = (
                h1[2] * h2[2] < 0
                and len_ok
                and angle_diff_deg(h1[5], h2[5]) <= 16.0
                and 8.0 <= h1[4] <= 58.0
                and 8.0 <= h2[4] <= 58.0
                and h1[6] > 0.5
                and h2[6] > 0.5
            )
            if u_ok or z_ok:
                found_units.append(([bpid, h1[1], h2[1]], bL, 0.5 * (h1[3] + h2[3]), 0.5 * (h1[4] + h2[4])))
                continue
        # Record inward-barbed 1-hook candidates for Stage B hysteresis if >=3 confirmed 2-barb units exist!
        hb = h1 if h1 is not None else h2
        if hb is not None and hb[6] > 0.5:
            one_barb_cands.append((bpid, hb[1], bL, hb[3], hb[4]))

    # Require >= 3 repeated confirmed 2-barb rebar units across the drawing (kills any isolated accidental match!)
    if len(found_units) < 3:
        return set()
    res = {pid for u, _, _, _ in found_units for pid in u}

    # Stage B hysteresis: recover 1-barb slab bars (where vectorizer dropped the 2nd tiny barb!)
    # strictly matching the established drawing's robust p20..p80 rebar length, barb length, and barb angle
    # (immune to single long wall/beam accidental 2-barb outliers!).
    bar_lens = [u[1] for u in found_units]
    barb_lens = [u[2] for u in found_units]
    barb_das = [u[3] for u in found_units]
    lo_bL = 0.60 * float(np.percentile(bar_lens, 20))
    hi_bL = 1.38 * float(np.percentile(bar_lens, 80))
    lo_hL = 0.55 * float(np.percentile(barb_lens, 20))
    hi_hL = 1.60 * float(np.percentile(barb_lens, 80))
    med_da = float(np.median(barb_das))
    for bpid, hpid, bL, hL, da in one_barb_cands:
        if lo_bL <= bL <= hi_bL and lo_hL <= hL <= hi_hL and abs(da - med_da) <= 12.0:
            res.add(bpid)
            res.add(hpid)
    return res


def find_beam_hanger_rebar(
    prims: list[dict[str, Any]],
    unlabeled_ids: list[int],
    beam_ids: set[int],
    grid_us: list[float],
    grid_vs: list[float],
    theta0: float,
    env: tuple[float, float, float, float],
    min_pairs: int = 5,
    col_boxes: list[tuple[float, float, float, float]] | None = None,
) -> set[int]:
    """Detect universal CAD bent-up hanger rebar (`吊筋` \\_/ trapezoids) at secondary beam crossings.

    On dense small-scale beam plans (`w_beam < 11px`), beam hanger stirrups appear as compact
    inward-slanted trapezoid leg pairs (4.2..16.5px, mirror-angled across the beam axis) sitting
    directly along concrete beams away from column boxes. Once `>= min_pairs` symmetric 2-leg
    trapezoids confirm the convention and leg length/angle, Stage B hysteresis also recovers
    single legs sitting strictly on beam-to-beam crossings, plus bottom bars and top horizontal ears.
    """
    if not beam_ids or not unlabeled_ids:
        return set()
    theta1 = (theta0 + 90.0) % 180.0
    bh: list[tuple[float, float, float]] = []
    bv: list[tuple[float, float, float]] = []
    for bid in beam_ids:
        p = prims[bid]
        if p["type"] != "line":
            continue
        ang = line_angle_deg(p)
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= 3.0:
            bh.append((0.5 * (v1 + v2), min(u1, u2), max(u1, u2)))
        elif angle_diff_deg(ang, theta1) <= 3.0:
            bv.append((0.5 * (u1 + u2), min(v1, v2), max(v1, v2)))
    if not bh and not bv:
        return set()

    def _in_column_zone(x: float, y: float, u: float, v: float) -> bool:
        if col_boxes:
            return any(b[0] - 5.0 <= x <= b[2] + 5.0 and b[1] - 5.0 <= y <= b[3] + 5.0 for b in col_boxes)
        return bool(
            grid_us
            and grid_vs
            and any(abs(u - gu) <= 12.0 for gu in grid_us)
            and any(abs(v - gv) <= 12.0 for gv in grid_vs)
        )

    def _near_any_beam(u: float, v: float) -> bool:
        return (
            any(abs(v - by) <= 9.0 and bu0 - 4.0 <= u <= bu1 + 4.0 for by, bu0, bu1 in bh)
            or any(abs(u - bx) <= 9.0 and bv0 - 4.0 <= v <= bv1 + 4.0 for bx, bv0, bv1 in bv)
        )

    unlab_set = set(unlabeled_ids)
    cands_h = []
    cands_v = []
    for pid in unlabeled_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (4.2 <= L <= 16.5):
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
        if _in_column_zone(cx, cy, um, vm) or not _near_any_beam(um, vm):
            continue
        ang = line_angle_deg(p)
        du, dv = abs(u2 - u1), abs(v2 - v1)
        if angle_diff_deg(ang, theta0) >= 30.0 and angle_diff_deg(ang, theta1) >= 6.0 and 4.0 <= dv <= 14.0:
            ut, vt, ub, vb = (u1, v1, u2, v2) if v1 < v2 else (u2, v2, u1, v1)
            cands_h.append((pid, um, vm, ang, L, ut, vt, ub, vb))
        if angle_diff_deg(ang, theta1) >= 30.0 and angle_diff_deg(ang, theta0) >= 6.0 and 4.0 <= du <= 14.0:
            ul, vl, ur, vr = (u1, v1, u2, v2) if u1 < u2 else (u2, v2, u1, v1)
            cands_v.append((pid, vm, um, ang, L, vl, ul, vr, ur))

    hanger_pids: set[int] = set()
    conf_angs: list[float] = []
    conf_lens: list[float] = []
    n_pairs = 0
    for clist, axis_ang in ((cands_h, theta0), (cands_v, theta1)):
        for i in range(len(clist)):
            p1, s1, c1, a1, L1, st1, ct1, sb1, cb1 = clist[i]
            for j in range(i + 1, len(clist)):
                p2, s2, c2, a2, L2, st2, ct2, sb2, cb2 = clist[j]
                if not (0.62 * L1 <= L2 <= 1.62 * L1):
                    continue
                if not (4.0 <= abs(s2 - s1) <= 24.0 and abs(c2 - c1) <= 3.5):
                    continue
                if abs(((a1 + a2 - 2.0 * axis_ang + 90.0) % 180.0) - 90.0) > 22.0 or angle_diff_deg(a1, a2) < 16.0:
                    continue
                d_top, d_bot = abs(st2 - st1), abs(sb2 - sb1)
                if abs(d_top - d_bot) >= 2.0 and min(d_top, d_bot) >= 2.2:
                    hanger_pids.add(p1)
                    hanger_pids.add(p2)
                    conf_angs.extend([a1, a2])
                    conf_lens.extend([L1, L2])
                    n_pairs += 1
                    if d_bot < d_top:
                        ns0, ns1, nc = min(sb1, sb2), max(sb1, sb2), 0.5 * (cb1 + cb2)
                        ws0, ws1, wc = min(st1, st2), max(st1, st2), 0.5 * (ct1 + ct2)
                    else:
                        ns0, ns1, nc = min(st1, st2), max(st1, st2), 0.5 * (ct1 + ct2)
                        ws0, ws1, wc = min(sb1, sb2), max(sb1, sb2), 0.5 * (cb1 + cb2)
                    for qid in unlabeled_ids:
                        if qid in hanger_pids or qid not in unlab_set:
                            continue
                        q = prims[qid]
                        if q["type"] != "line" or not (3.0 <= q["length"] <= 18.0):
                            continue
                        if angle_diff_deg(line_angle_deg(q), axis_ang) > 6.0:
                            continue
                        qu1, qv1 = rotate_point(q["x1"], q["y1"], theta0)
                        qu2, qv2 = rotate_point(q["x2"], q["y2"], theta0)
                        qs0, qs1, qc = (
                            (min(qu1, qu2), max(qu1, qu2), 0.5 * (qv1 + qv2))
                            if axis_ang == theta0
                            else (min(qv1, qv2), max(qv1, qv2), 0.5 * (qu1 + qu2))
                        )
                        # Bottom bar between narrow ends OR short top ears extending outward from wide ends
                        if abs(qc - nc) <= 3.5 and qs0 >= ns0 - 4.0 and qs1 <= ns1 + 4.0:
                            hanger_pids.add(qid)
                        elif abs(qc - wc) <= 3.5 and q["length"] <= 11.5 and (
                            (abs(qs1 - ws0) <= 3.5 and qs0 >= ws0 - 12.5)
                            or (abs(qs0 - ws1) <= 3.5 and qs1 <= ws1 + 12.5)
                        ):
                            hanger_pids.add(qid)

    if n_pairs < min_pairs:
        return set()

    # Stage B hysteresis: recover single hanger legs matching established length & angle on beam crossings
    lo_L, hi_L = min(conf_lens) * 0.85, max(conf_lens) * 1.15
    for clist in (cands_h, cands_v):
        for pid, _s, _c, a, L, *_ in clist:
            if pid in hanger_pids:
                continue
            if not (lo_L <= L <= hi_L):
                continue
            if not any(angle_diff_deg(a, ca) <= 4.0 for ca in conf_angs):
                continue
            p = prims[pid]
            um, vm = rotate_point(0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"]), theta0)
            on_bh = any(abs(vm - by) <= 7.0 and bu0 - 4.0 <= um <= bu1 + 4.0 for by, bu0, bu1 in bh)
            on_bv = any(abs(um - bx) <= 7.0 and bv0 - 4.0 <= vm <= bv1 + 4.0 for bx, bv0, bv1 in bv)
            if on_bh and on_bv:
                hanger_pids.add(pid)
    return hanger_pids


def classify_glass_cross_section(
    gray: np.ndarray,
    p: dict[str, Any],
    half_w: int = 13,
) -> tuple[bool, str, float]:
    """First-principles physics check for CAD multi-pane windows (`glass`) directly on raw grayscale ink!

    Samples 11 perpendicular cross-sections along [0.18, 0.82] of the line and takes the pixelwise median
    (eliminating any perpendicular crossing walls/ticks/text!).
    Returns (is_glass, signature_tag, band_center_offset_px):
      - '4pane' : >= 4 distinct dark runs (<175) in a compact window band (7..22px, dark_px >= 7)
      - 'fused4': 3 dark runs where the MIDDLE run is a fused 2-pane dark core (width >= 4px, min < 90)
                  flanked by outer sill panes on BOTH sides (separates dense 4-line windows from wall+grid!)
      - '3pane' : 3 symmetric crisp dark runs (gaps 3..5px, |g1-g2| <= 1, all dark < 95, mid_w >= 2)
    """
    if p["type"] != "line":
        return False, "", 0.0
    L = float(p.get("length", 0.0))
    if not (22.0 <= L <= 4500.0):
        return False, "", 0.0
    H, W = gray.shape[:2]
    x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
    ang = math.atan2(y2 - y1, x2 - x1)
    nx, ny = -math.sin(ang), math.cos(ang)
    n_st = 21 if L > 1100.0 else (15 if L > 300.0 else 11)
    ts = np.linspace(0.08 if L > 1100.0 else (0.14 if L > 300.0 else 0.18), 0.92 if L > 1100.0 else (0.86 if L > 300.0 else 0.82), n_st, dtype=np.float32)
    ds = np.arange(-half_w, half_w + 1, 1.0, dtype=np.float32)
    bxs = x1 + ts[:, None] * (x2 - x1) + ds[None, :] * nx
    bys = y1 + ts[:, None] * (y2 - y1) + ds[None, :] * ny
    ix = np.clip(np.round(bxs).astype(np.int32), 0, W - 1)
    iy = np.clip(np.round(bys).astype(np.int32), 0, H - 1)
    med = np.median(gray[iy, ix], axis=0)

    dark = med < 175.0
    runs: list[tuple[int, int, int, float]] = []
    in_r = False
    s = 0
    for k, v in enumerate(dark):
        if v and not in_r:
            in_r = True
            s = k
        elif not v and in_r:
            runs.append((s, k - 1, k - s, float(med[s:k].min())))
            in_r = False
    if in_r:
        runs.append((s, len(dark) - 1, len(dark) - s, float(med[s:].min())))
    if not runs:
        return False, "", 0.0

    center_idx = float(half_w)
    c_idx = min(range(len(runs)), key=lambda i: abs(0.5 * (runs[i][0] + runs[i][1]) - center_idx))
    if abs(0.5 * (runs[c_idx][0] + runs[c_idx][1]) - center_idx) > 3.5:
        return False, "", 0.0
    lo = hi = c_idx
    max_gap_link = 7 if half_w >= 16 else 6
    while lo > 0 and (runs[lo][0] - runs[lo - 1][1] - 1) <= max_gap_link:
        lo -= 1
    while hi < len(runs) - 1 and (runs[hi + 1][0] - runs[hi][1] - 1) <= max_gap_link:
        hi += 1
    band = runs[lo : hi + 1]
    nb = len(band)
    span = band[-1][1] - band[0][0] + 1
    dark_px = sum(r[2] for r in band)
    band_center_off = 0.5 * (band[0][0] + band[-1][1]) - center_idx

    max_span4 = 28 if half_w >= 16 else 22
    if nb >= 4 and 7 <= span <= max_span4 and dark_px >= 7:
        return True, "4pane", band_center_off
    if nb == 3 and 7 <= span <= (22 if half_w >= 16 else 18) and dark_px >= 7:
        if band[1][2] >= 4 and band[1][3] < 90.0:
            return True, "fused4", band_center_off
        g1_f = band[1][0] - band[0][1] - 1
        g2_f = band[2][0] - band[1][1] - 1
        outer_fused = (band[0][2] >= 4 and band[0][3] < 60.0 and g1_f <= 2) or (
            band[2][2] >= 4 and band[2][3] < 60.0 and g2_f <= 2
        )
        if outer_fused and 9 <= span <= 16 and max(g1_f, g2_f) >= 3:
            return True, "fused4", band_center_off
    if nb == 3 and 9 <= span <= (22 if half_w >= 16 else 16) and dark_px >= 6:
        g1 = band[1][0] - band[0][1] - 1
        g2 = band[2][0] - band[1][1] - 1
        # Require crisp pure-white valleys between panes (>210) AND white exterior/room air on BOTH outer sides!
        if 3 <= g1 <= 6 and 3 <= g2 <= 6 and abs(g1 - g2) <= 1 and max(r[3] for r in band) < 95.0 and band[1][2] >= 2:
            v1_max = float(med[band[0][1] + 1 : band[1][0]].max()) if band[1][0] > band[0][1] + 1 else 0.0
            v2_max = float(med[band[1][1] + 1 : band[2][0]].max()) if band[2][0] > band[1][1] + 1 else 0.0
            left_air = float(med[max(0, band[0][0] - 3) : band[0][0]].max()) if band[0][0] > 0 else 0.0
            right_air = float(med[band[2][1] + 1 : min(len(med), band[2][1] + 4)].max()) if band[2][1] + 1 < len(med) else 0.0
            if v1_max >= 215.0 and v2_max >= 215.0 and left_air >= 230.0 and right_air >= 230.0:
                return True, "3pane", band_center_off
    return False, "", 0.0


def find_flush_l_columns(
    prims: list[dict[str, Any]],
    support_ids: set[int],
    cand_ids: list[int],
    theta0: float,
    target_w: float,
    target_h: float,
    corner_tol: float = 7.5,
) -> list[dict[str, Any]]:
    """Detect 2-sided L-shaped corner columns whose OTHER two edges merged into orthogonal beam lines!

    Strictly gated to match the established modal column dimensions (target_w, target_h) within +/-35%,
    and requires BOTH open ends to terminate squarely on perpendicular support lines!
    """
    if not support_ids or not cand_ids or target_w < 9.0 or target_h < 9.0:
        return []
    theta1 = (theta0 + 90.0) % 180.0
    lo_s = min(target_w, target_h) * 0.68
    hi_s = max(target_w, target_h) * 1.38

    sup_h = []
    sup_v = []
    for pid in support_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        ang = line_angle_deg(p)
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= 3.0:
            sup_h.append((min(u1, u2), max(u1, u2), 0.5 * (v1 + v2)))
        elif angle_diff_deg(ang, theta1) <= 3.0:
            sup_v.append((min(v1, v2), max(v1, v2), 0.5 * (u1 + u2)))

    h_cands = []
    v_cands = []
    for pid in cand_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (lo_s <= L <= hi_s):
            continue
        ang = line_angle_deg(p)
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= 3.5:
            h_cands.append((pid, min(u1, u2), max(u1, u2), 0.5 * (v1 + v2)))
        elif angle_diff_deg(ang, theta1) <= 3.5:
            v_cands.append((pid, min(v1, v2), max(v1, v2), 0.5 * (u1 + u2)))

    def _has_h(u0: float, u1: float, vt: float) -> bool:
        return any(abs(sv - vt) <= corner_tol and su0 <= u0 + corner_tol and su1 >= u1 - corner_tol for su0, su1, sv in sup_h)

    def _has_v(v0: float, v1: float, ut: float) -> bool:
        return any(abs(su - ut) <= corner_tol and sv0 <= v0 + corner_tol and sv1 >= v1 - corner_tol for sv0, sv1, su in sup_v)

    out: list[dict[str, Any]] = []
    used: set[int] = set()
    for hp, hu0, hu1, hv in h_cands:
        if hp in used:
            continue
        for vp, vv0, vv1, vu in v_cands:
            if vp in used:
                continue
            # Check if they share ONE corner (4 corner combos) and the opposite open ends land on H+V supports!
            c_l = abs(vu - hu0) <= corner_tol
            c_r = abs(vu - hu1) <= corner_tol
            c_t = abs(hv - vv0) <= corner_tol
            c_b = abs(hv - vv1) <= corner_tol
            if not ((c_l or c_r) and (c_t or c_b)):
                continue
            ul, ur = hu0, hu1
            vt, vb = vv0, vv1
            open_u = ur if c_l else ul
            open_v = vb if c_t else vt
            if _has_h(ul, ur, open_v) and _has_v(vt, vb, open_u):
                used.add(hp)
                used.add(vp)
                pids = [hp, vp]
                xs0 = [prims[k]["bbox"][0] for k in pids]
                ys0 = [prims[k]["bbox"][1] for k in pids]
                xs1 = [prims[k]["bbox"][2] for k in pids]
                ys1 = [prims[k]["bbox"][3] for k in pids]
                out.append(
                    {
                        "pids": pids,
                        "bbox_orig": (min(xs0), min(ys0), max(xs1), max(ys1)),
                        "bbox_uv": (ul, vt, ur, vb),
                        "w": ur - ul,
                        "h": vb - vt,
                        "cx": 0.5 * (min(xs0) + max(xs1)),
                        "cy": 0.5 * (min(ys0) + max(ys1)),
                        "u_c": 0.5 * (ul + ur),
                        "v_c": 0.5 * (vt + vb),
                        "fill_ratio": 0.0,
                        "l_shape": True,
                    }
                )
                break
    return out


def find_grid_intersection_columns(
    prims: list[dict[str, Any]],
    cand_ids: list[int],
    support_ids: set[int],
    grid_us: list[float],
    grid_vs: list[float],
    theta0: float,
    env: tuple[float, float, float, float],
    min_nodes_3side: int = 6,
) -> tuple[set[int], float, float]:
    """Scale-invariant symmetric grid-intersection column perimeter detector.

    In frame plans (structural steel/concrete & gridded architectural plans), identical columns
    sit centered on grid intersections `(gu, gv)` with half-dimensions `(hw, hh)`. Even when
    intersecting beams/walls break or merge 1-3 sides of a column square, the remaining short
    orthogonal column edges form a razor-sharp symmetric 1D peak at `±hw` and `±hh` across the
    grid! Strictly requires `>= min_nodes_3side` distinct 3-sided grid intersections AND both
    +/- sides populated (>=6 each) so non-column drawings have 0% FP.
    """
    if len(grid_us) < 2 or len(grid_vs) < 2 or not cand_ids:
        return set(), 0.0, 0.0
    theta1 = (theta0 + 90.0) % 180.0

    v_offs: list[tuple[float, int, int, int, int, float, float, float]] = []
    h_offs: list[tuple[float, int, int, int, int, float, float, float]] = []
    for pid in cand_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (3.0 <= L <= 48.0):
            continue
        ang = line_angle_deg(p)
        is_h = angle_diff_deg(ang, theta0) <= 4.5
        is_v = angle_diff_deg(ang, theta1) <= 4.5
        if not (is_h or is_v):
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] - 25.0 <= cx <= env[2] + 25.0 and env[1] - 25.0 <= cy <= env[3] + 25.0):
            continue
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
        gi = min(range(len(grid_us)), key=lambda k: abs(um - grid_us[k]))
        gj = min(range(len(grid_vs)), key=lambda k: abs(vm - grid_vs[k]))
        gu, gv = grid_us[gi], grid_vs[gj]
        if abs(um - gu) > 26.0 or abs(vm - gv) > 26.0:
            continue
        if max(abs(u1 - gu), abs(u2 - gu), abs(v1 - gv), abs(v2 - gv)) > 28.0:
            continue
        if is_v:
            du = um - gu
            if 4.5 <= abs(du) <= 24.0 and abs(vm - gv) <= abs(du) * 1.15 + 3.0 and L <= 2.4 * abs(du) + 5.0:
                v_offs.append((abs(du), 1 if du > 0 else -1, pid, gi, gj, L, min(v1, v2) - gv, max(v1, v2) - gv))
        else:
            dv = vm - gv
            if 4.5 <= abs(dv) <= 24.0 and abs(um - gu) <= abs(dv) * 1.15 + 3.0 and L <= 2.4 * abs(dv) + 5.0:
                h_offs.append((abs(dv), 1 if dv > 0 else -1, pid, gi, gj, L, min(u1, u2) - gu, max(u1, u2) - gu))

    if len(v_offs) < 12 or len(h_offs) < 12:
        return set(), 0.0, 0.0

    def _find_peak(offs):
        hist = np.zeros(26, dtype=float)
        for d, _sgn, _pid, _gi, _gj, _L, _a0, _a1 in offs:
            b = int(round(d))
            if 4 <= b <= 24:
                hist[b] += 1.0
        best_b = int(np.argmax(hist))
        in_peak = [o for o in offs if abs(o[0] - best_b) <= 2.0]
        n_pos = len({(o[3], o[4]) for o in in_peak if o[1] > 0})
        n_neg = len({(o[3], o[4]) for o in in_peak if o[1] < 0})
        med_d = float(np.median([o[0] for o in in_peak])) if in_peak else 0.0
        return med_d, n_pos, n_neg

    hw, vp, vn = _find_peak(v_offs)
    hh, hp, hn = _find_peak(h_offs)
    if min(vp, vn, hp, hn) < min_nodes_3side or hw < 4.5 or hh < 4.5:
        return set(), 0.0, 0.0
    if not (0.50 <= (hw / max(1.0, hh)) <= 2.0):
        return set(), 0.0, 0.0

    tol_d = max(2.2, 0.24 * min(hw, hh))
    by_node: dict[tuple[int, int], list[tuple[str, int, float]]] = collections.defaultdict(list)
    # Track 1-sided candidate edges with exact center offset so confirmed grid-column frames
    # can also recover 1-sided grid-intersection column faces even when beams are narrower than columns!
    by_node_detail: dict[tuple[int, int], list[tuple[str, int, float, float, float]]] = collections.defaultdict(list)
    for d, sgn, pid, gi, gj, L, a0, a1 in v_offs:
        if abs(d - hw) <= tol_d and a0 >= -hh - 3.5 and a1 <= hh + 3.5:
            by_node[(gi, gj)].append((f"v{sgn}", pid, L))
            by_node_detail[(gi, gj)].append((f"v{sgn}", pid, L, abs(d - hw), abs(0.5 * (a0 + a1))))
    for d, sgn, pid, gi, gj, L, a0, a1 in h_offs:
        if abs(d - hh) <= tol_d and a0 >= -hw - 3.5 and a1 <= hw + 3.5:
            by_node[(gi, gj)].append((f"h{sgn}", pid, L))
            by_node_detail[(gi, gj)].append((f"h{sgn}", pid, L, abs(d - hh), abs(0.5 * (a0 + a1))))

    n_3side = sum(1 for v in by_node.values() if len({x[0] for x in v}) >= 3)
    if n_3side < min_nodes_3side:
        return set(), 0.0, 0.0

    # Index support lines (beams/walls) to also confirm 1-sided grid-intersection columns whose other 2-3 sides
    # are collinearly merged into flush beams/walls or crossed by narrower beams!
    sup_h: list[tuple[float, float, float]] = []
    sup_v: list[tuple[float, float, float]] = []
    for pid in support_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        ang = line_angle_deg(p)
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        if angle_diff_deg(ang, theta0) <= 3.0:
            sup_h.append((min(u1, u2), max(u1, u2), 0.5 * (v1 + v2)))
        elif angle_diff_deg(ang, theta1) <= 3.0:
            sup_v.append((min(v1, v2), max(v1, v2), 0.5 * (u1 + u2)))

    out_pids: set[int] = set()
    for (gi, gj), items in by_node.items():
        sides = {x[0] for x in items}
        if len(sides) >= 2:
            for _s, pid, _L in items:
                out_pids.add(pid)
        elif len(sides) == 1 and max(x[2] for x in items) >= 0.55 * min(2.0 * hw, 2.0 * hh):
            gu, gv = grid_us[gi], grid_vs[gj]
            sup_sides = 0
            for sgn in (-1, 1):
                if f"h{sgn}" not in sides:
                    vtgt = gv + sgn * hh
                    if any(abs(sv - vtgt) <= 3.2 and su0 <= gu - hw + 4.0 and su1 >= gu + hw - 4.0 for su0, su1, sv in sup_h):
                        sup_sides += 1
                if f"v{sgn}" not in sides:
                    utgt = gu + sgn * hw
                    if any(abs(su - utgt) <= 3.2 and sv0 <= gv - hh + 4.0 and sv1 >= gv + hh - 4.0 for sv0, sv1, su in sup_v):
                        sup_sides += 1
            if sup_sides >= 2:
                for _s, pid, _L in items:
                    out_pids.add(pid)
            else:
                # Exact-perimeter 1-sided grid-node face: sits at exact ±hw/±hh (<=1.5px), centered on the
                # perpendicular grid axis (<=2.8px), full column length, with a support beam entering the node!
                near_rad = max(hw, hh) + 5.5
                has_node_sup = (
                    any(abs(sv - gv) <= near_rad and su0 <= gu + near_rad and su1 >= gu - near_rad for su0, su1, sv in sup_h)
                    or any(abs(su - gu) <= near_rad and sv0 <= gv + near_rad and sv1 >= gv - near_rad for sv0, sv1, su in sup_v)
                )
                if has_node_sup:
                    for side_tag, pid, L, err_d, ctr_off in by_node_detail[(gi, gj)]:
                        tgt_L = 2.0 * hh if side_tag.startswith("v") else 2.0 * hw
                        if err_d <= 1.5 and ctr_off <= 2.8 and 0.68 * tgt_L <= L <= 1.28 * tgt_L:
                            out_pids.add(pid)

    # Secondary 1-grid-axis symmetric column pairs (ONLY on confirmed gridded-column frames!):
    # Recovers intermediate columns centered on ONE grid axis (at a secondary beam crossing) whose two
    # opposite faces sit symmetrically at ±hw around `gu` (or ±hh around `gv`), plus their perpendicular caps!
    v_by_g: dict[int, list[tuple[int, int, float, float]]] = collections.defaultdict(list)
    h_by_g: dict[int, list[tuple[int, int, float, float]]] = collections.defaultdict(list)
    rem_h_caps: list[tuple[int, float, float, float]] = []
    rem_v_caps: list[tuple[int, float, float, float]] = []
    for pid in cand_ids:
        if pid in out_pids:
            continue
        p = prims[pid]
        if p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] - 25.0 <= cx <= env[2] + 25.0 and env[1] - 25.0 <= cy <= env[3] + 25.0):
            continue
        ang = line_angle_deg(p)
        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
        um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
        if angle_diff_deg(ang, theta1) <= 4.5 and 0.45 * 2.0 * hh <= L <= 1.38 * 2.0 * hh:
            rem_v_caps.append((pid, um, vm, L))
            gi = min(range(len(grid_us)), key=lambda k: abs(um - grid_us[k]))
            du = um - grid_us[gi]
            if abs(abs(du) - hw) <= 2.0:
                v_by_g[gi].append((pid, 1 if du > 0 else -1, vm, L))
        elif angle_diff_deg(ang, theta0) <= 4.5 and 0.45 * 2.0 * hw <= L <= 1.38 * 2.0 * hw:
            rem_h_caps.append((pid, um, vm, L))
            gj = min(range(len(grid_vs)), key=lambda k: abs(vm - grid_vs[k]))
            dv = vm - grid_vs[gj]
            if abs(abs(dv) - hh) <= 2.0:
                h_by_g[gj].append((pid, 1 if dv > 0 else -1, um, L))

    for gi, lst in v_by_g.items():
        gu = grid_us[gi]
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                if lst[a][1] * lst[b][1] < 0 and abs(lst[a][2] - lst[b][2]) <= 4.0:
                    out_pids.add(lst[a][0])
                    out_pids.add(lst[b][0])
                    vc = 0.5 * (lst[a][2] + lst[b][2])
                    for kpid, kum, kvm, _kL in rem_h_caps:
                        if abs(kum - gu) <= 3.5 and abs(abs(kvm - vc) - hh) <= 2.5:
                            out_pids.add(kpid)
    for gj, lst in h_by_g.items():
        gv = grid_vs[gj]
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                if lst[a][1] * lst[b][1] < 0 and abs(lst[a][2] - lst[b][2]) <= 4.0:
                    out_pids.add(lst[a][0])
                    out_pids.add(lst[b][0])
                    uc = 0.5 * (lst[a][2] + lst[b][2])
                    for kpid, kum, kvm, _kL in rem_v_caps:
                        if abs(kvm - gv) <= 3.5 and abs(abs(kum - uc) - hw) <= 2.5:
                            out_pids.add(kpid)

    return out_pids, 2.0 * hw, 2.0 * hh


def find_circular_grid_columns(
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    axis_bubble_ids: set[int],
    grid_us: list[float],
    grid_vs: list[float],
    theta0: float,
    env: tuple[float, float, float, float],
) -> list[tuple[float, float, float]]:
    """First-principles radial-isotropy detector for circular structural columns centered on grid intersections.

    A circular column of radius `r` crossed by orthogonal grid/wall lines breaks into tiny skeleton arcs
    that generic circle vectorizers miss, yet retains 12/12 dark off-axis radial samples (22.5/45/67.5 deg)
    at constant radius `r`, pure-white exterior at `r + 2.5` along all 4 diagonal 45-deg rays (which
    mathematically rejects square columns whose corners protrude to `1.414 * hw`), and hollow white interior.
    """
    if not (grid_us and grid_vs):
        return []
    H, W = gray.shape[:2]
    rad0 = math.radians(theta0)
    cos0, sin0 = math.cos(rad0), math.sin(rad0)
    angs_22 = np.radians([22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5]) + rad0
    angs_45 = np.radians([45.0, 135.0, 225.0, 315.0]) + rad0
    all_a = np.concatenate([angs_22, angs_45])
    ca, sa = np.cos(all_a), np.sin(all_a)
    rs_scan = np.arange(5.0, 22.0, 0.5)
    bub_pts = [(prims[i]["cx"], prims[i]["cy"]) for i in axis_bubble_ids if prims[i]["type"] == "circle"]

    found: list[tuple[float, float, float]] = []
    for gu in grid_us:
        for gv in grid_vs:
            cx0 = gu * cos0 - gv * sin0
            cy0 = gu * sin0 + gv * cos0
            if not (env[0] + 25.0 <= cx0 <= env[2] - 25.0 and env[1] + 25.0 <= cy0 <= env[3] - 25.0):
                continue
            if any(math.hypot(bx - cx0, by - cy0) <= 16.0 for bx, by in bub_pts):
                continue
            best = None
            for dx in (-1.0, 0.0, 1.0):
                for dy in (-1.0, 0.0, 1.0):
                    cx, cy = cx0 + dx, cy0 + dy
                    xs = np.clip(cx + np.outer(ca, rs_scan), 0.0, W - 2.0)
                    ys = np.clip(cy + np.outer(sa, rs_scan), 0.0, H - 2.0)
                    x0, y0 = xs.astype(np.int32), ys.astype(np.int32)
                    fx, fy = xs - x0, ys - y0
                    vals = (
                        gray[y0, x0] * (1.0 - fx) * (1.0 - fy)
                        + gray[y0, x0 + 1] * fx * (1.0 - fy)
                        + gray[y0 + 1, x0] * (1.0 - fx) * fy
                        + gray[y0 + 1, x0 + 1] * fx * fy
                    )
                    for ri_idx in range(4, len(rs_scan) - 5):
                        r0 = float(rs_scan[ri_idx])
                        if not (7.0 <= r0 <= 18.0):
                            continue
                        ring_v = vals[:, ri_idx - 1 : ri_idx + 2].min(axis=1)
                        if int((ring_v < 150.0).sum()) < 12:
                            continue
                        if int((vals[:, ri_idx] < 175.0).sum()) < 10:
                            continue
                        out_idx = min(len(rs_scan) - 1, ri_idx + 5)
                        if int((vals[8:, out_idx] > 210.0).sum()) < 4 or int((vals[:8, out_idx] > 200.0).sum()) < 4:
                            continue
                        in_idx = max(0, ri_idx - 5)
                        if int((vals[:, in_idx] > 180.0).sum()) < 5:
                            continue
                        sc = float(vals[:, ri_idx].mean())
                        if best is None or sc < best[0]:
                            best = (sc, cx, cy, r0)
            if best is not None:
                found.append((best[1], best[2], best[3]))
    return found


def build_endpoint_adjacency(
    prims: list[dict[str, Any]],
    cand_ids: list[int],
    tol: float = 4.0,
) -> dict[int, set[int]]:
    cell = max(8.0, tol * 2.5)
    grid: dict[tuple[int, int], list[tuple[int, float, float]]] = collections.defaultdict(list)
    pts_by_pid: dict[int, list[tuple[float, float]]] = {}
    for pid in cand_ids:
        p = prims[pid]
        if p["type"] != "line":
            continue
        pts = [(p["x1"], p["y1"]), (p["x2"], p["y2"])]
        pts_by_pid[pid] = pts
        for x, y in pts:
            grid[(int(x // cell), int(y // cell))].append((pid, x, y))

    adj: dict[int, set[int]] = collections.defaultdict(set)
    for pid, pts in pts_by_pid.items():
        for x, y in pts:
            gx, gy = int(x // cell), int(y // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for qid, qx, qy in grid.get((gx + dx, gy + dy), ()):
                        if qid != pid and math.hypot(qx - x, qy - y) <= tol:
                            adj[pid].add(qid)
                            adj[qid].add(pid)
    return adj


def prim_sample_points(p: dict[str, Any], n: int = 9) -> np.ndarray:
    t = p["type"]
    if t == "line":
        ts = np.linspace(0.0, 1.0, n, dtype=np.float32)
        xs = p["x1"] + ts * (p["x2"] - p["x1"])
        ys = p["y1"] + ts * (p["y2"] - p["y1"])
        return np.column_stack([xs, ys])
    if t == "circle":
        angs = np.linspace(0.0, 2.0 * math.pi, max(12, n), endpoint=False, dtype=np.float32)
        return np.column_stack([p["cx"] + p["r"] * np.cos(angs), p["cy"] + p["r"] * np.sin(angs)])
    angs = np.linspace(p["a0"], p["a1"], n, dtype=np.float32)
    return np.column_stack([p["cx"] + p["r"] * np.cos(angs), p["cy"] + p["r"] * np.sin(angs)])


def extract_primitive_features(
    prims: list[dict[str, Any]],
    theta0: float,
    W: int,
    H: int,
    env: tuple[float, float, float, float],
    w_main: float,
    ocr_texts: list[dict[str, Any]],
) -> dict[int, dict[str, float]]:
    diag_canvas = max(1.0, math.hypot(W, H))
    line_ids = [i for i, p in enumerate(prims) if p["type"] == "line"]
    adj = build_endpoint_adjacency(prims, line_ids, tol=4.5)
    pairs = find_parallel_line_pairs(
        prims,
        line_ids,
        min_gap=max(1.5, 0.15 * w_main),
        max_gap=min(42.0, 2.6 * w_main),
        min_overlap=12.0,
        ang_tol_deg=2.0,
    )
    par_gaps: dict[int, list[float]] = collections.defaultdict(list)
    for a, b, gap, _ov in pairs:
        par_gaps[a].append(gap)
        par_gaps[b].append(gap)

    feats: dict[int, dict[str, float]] = {}
    theta1 = (theta0 + 90.0) % 180.0
    for i, p in enumerate(prims):
        bx0, by0, bx1, by1 = p["bbox"]
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        in_env = 1.0 if (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]) else 0.0
        if p["type"] == "line":
            L = float(p.get("length", 0.0))
            ang = line_angle_deg(p)
            ortho_dev = min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1))
            gaps = par_gaps.get(i, [])
            feats[i] = {
                "type_id": 0.0,
                "len_norm": L / diag_canvas,
                "len_w": L / max(1.0, w_main),
                "ortho_dev": ortho_dev,
                "is_ortho": 1.0 if ortho_dev <= 3.0 else 0.0,
                "in_env": in_env,
                "ep_deg": float(len(adj.get(i, ()))),
                "par_cnt": float(len(gaps)),
                "par_min_gap_w": (min(gaps) / max(1.0, w_main)) if gaps else -1.0,
            }
        elif p["type"] == "arc":
            r = float(p.get("r", 0.0))
            feats[i] = {
                "type_id": 1.0,
                "len_norm": (r * math.radians(p.get("span_deg", 90.0))) / diag_canvas,
                "len_w": r / max(1.0, w_main),
                "ortho_dev": 0.0,
                "is_ortho": 0.0,
                "in_env": in_env,
                "ep_deg": 0.0,
                "par_cnt": 0.0,
                "par_min_gap_w": -1.0,
            }
        else:
            r = float(p.get("r", 0.0))
            feats[i] = {
                "type_id": 2.0,
                "len_norm": (2.0 * math.pi * r) / diag_canvas,
                "len_w": r / max(1.0, w_main),
                "ortho_dev": 0.0,
                "is_ortho": 0.0,
                "in_env": in_env,
                "ep_deg": 0.0,
                "par_cnt": 0.0,
                "par_min_gap_w": -1.0,
            }
    return feats
