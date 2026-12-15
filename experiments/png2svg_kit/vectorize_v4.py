"""Universal CAD Vectorizer v4 — High-F1, Low-Overshoot, Multi-Scale Geometric Extraction.

First-principles CAD vectorization pipeline (100% offline, general across architectural & structural plans):
1. Dark-ridge anti-aliased stroke separation (preserves 1px valleys between 2px-apart parallel CAD lines).
2. High-precision small dot-tick circle recovery (r=2.0..3.8px via close3->open5 + 4-diagonal radial
   symmetry + thin exiting cardinal rays — recovers CAD DIMBLK=DOT markers with near-zero FP).
3. Junction-aware tangent-continuous graph tracing + nearby-junction opposite-stub fusion.
4. MDL arc vs 1-line vs 2-segment polyline classification with orthogonal least-squares line fitting
   (kills junction-pull wobble!) and shallow large-radius CAD arc support (span >= 8.5 deg).
5. Parallel-safe joint least-squares collinear merging (fixes v3 angle-extrapolation splits without
   swallowing 1.5-2px parallel double-lines!), dot-circle line splitting, and white-gap splitting.
6. Band-subtracted 4-quadrant perpendicular-crossing 45/135-deg dimension tick recovery (~100% precision!).
7. Dual-thickness L0 pruning (keeps global cov_thick corner-fuzz suppression while protecting verified
   crossing dimension ticks).
8. Optional 2x upscaled local ROI micro-arc & fixture recovery (`micro_arc.py`).
"""

from __future__ import annotations

import collections
import math
from typing import Any

import cv2
import numpy as np
import sknw
from skimage.morphology import skeletonize


def dark_ridge_mask(gray: np.ndarray) -> np.ndarray:
    """Extract stroke cores while preserving 1px anti-aliased valleys between 2px-apart parallel CAD lines."""
    g = gray.astype(np.int16)
    core = g < 85
    mid = (g >= 85) & (g < 175)
    h_valley = np.zeros_like(core)
    h_valley[:, 1:-1] = (g[:, 1:-1] > g[:, :-2] + 20) & (g[:, 1:-1] > g[:, 2:] + 20)
    v_valley = np.zeros_like(core)
    v_valley[1:-1, :] = (g[1:-1, :] > g[:-2, :] + 20) & (g[1:-1, :] > g[2:, :] + 20)
    h_val2 = np.zeros_like(core)
    h_val2[:, 2:-2] = (
        (g[:, 2:-2] > 110)
        & ((g[:, :-4] < 60) | (g[:, 1:-3] < 60))
        & ((g[:, 3:-1] < 60) | (g[:, 4:] < 60))
    )
    v_val2 = np.zeros_like(core)
    v_val2[2:-2, :] = (
        (g[2:-2, :] > 110)
        & ((g[:-4, :] < 60) | (g[1:-3] < 60))
        & ((g[3:-1] < 60) | (g[4:, :] < 60))
    )
    return core | (mid & (~(h_valley | v_valley | h_val2 | v_val2)))


def fit_circle_kasa(pts: np.ndarray):
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x))])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    val = c + cx * cx + cy * cy
    if val <= 0 or not np.isfinite(val):
        return None
    r = math.sqrt(val)
    dists = np.abs(np.hypot(x - cx, y - cy) - r)
    return float(cx), float(cy), float(r), float(dists.mean()), float(dists.max())


def max_chord_dev(pts: np.ndarray) -> float:
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    L = math.hypot(v[0], v[1])
    if L < 1e-6:
        return float(np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1]).max())
    cross = np.abs((pts[:, 0] - p0[0]) * v[1] - (pts[:, 1] - p0[1]) * v[0])
    return float(cross.max() / L)


def _fit_line_lsq(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Fit orthogonal least-squares line to interior skeleton points (eliminates junction-node pull!)."""
    n = len(pts)
    if n < 6:
        return (float(pts[0, 0]), float(pts[0, 1]), float(pts[-1, 0]), float(pts[-1, 1]))
    trim = 2 if n >= 12 else 1
    core = pts[trim : n - trim]
    mean = core.mean(axis=0)
    centered = core - mean
    cov = centered.T @ centered
    _eigvals, eigvecs = np.linalg.eigh(cov)
    u = eigvecs[:, 1]
    t0 = float((pts[0] - mean) @ u)
    t1 = float((pts[-1] - mean) @ u)
    p0 = mean + t0 * u
    p1 = mean + t1 * u
    return (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))


def _two_seg_err_stats(pts: np.ndarray) -> tuple[float, float]:
    """Return (max_err, mean_err) of optimal 2-segment polyline split at max chord deviation."""
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    L = math.hypot(v[0], v[1])
    if L < 1e-6:
        idx = int(np.argmax(np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])))
    else:
        cross = np.abs((pts[:, 0] - p0[0]) * v[1] - (pts[:, 1] - p0[1]) * v[0])
        idx = int(np.argmax(cross))
    if idx <= 1 or idx >= len(pts) - 2:
        d = max_chord_dev(pts)
        return d, d * 0.5

    def seg_dists(sub: np.ndarray) -> np.ndarray:
        sv = sub[-1] - sub[0]
        sL = math.hypot(sv[0], sv[1])
        if sL < 1e-6:
            return np.hypot(sub[:, 0] - sub[0, 0], sub[:, 1] - sub[0, 1])
        return np.abs((sub[:, 0] - sub[0, 0]) * sv[1] - (sub[:, 1] - sub[0, 1]) * sv[0]) / sL

    d1 = seg_dists(pts[: idx + 1])
    d2 = seg_dists(pts[idx:])
    all_d = np.concatenate([d1, d2[1:]])
    return float(all_d.max()), float(all_d.mean())


def _verify_arc_on_ink(a: dict[str, Any], bw_dil: np.ndarray) -> float:
    H, W = bw_dil.shape
    n_samp = max(17, min(65, int(round(a["r"] * math.radians(a["span_deg"]))) + 2))
    angs = np.linspace(a["a0"], a["a1"], n_samp)
    xs = np.clip(np.round(a["cx"] + a["r"] * np.cos(angs)).astype(int), 0, W - 1)
    ys = np.clip(np.round(a["cy"] + a["r"] * np.sin(angs)).astype(int), 0, H - 1)
    return float(bw_dil[ys, xs].mean())


def _try_fit_arc_mdl_v4(pts: np.ndarray, bw_dil: np.ndarray) -> dict[str, Any] | None:
    """MDL circular-arc fitter supporting both tight fixture arcs and shallow large-radius CAD arcs."""
    n = len(pts)
    if n < 6:
        return None
    chord = math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1])
    d_dev = max_chord_dev(pts)
    fc = fit_circle_kasa(pts)
    if fc is None:
        return None
    cx, cy, r, mres, xres = fc
    if not (2.0 <= r <= 3000.0):
        return None

    angs = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    unw = np.unwrap(angs)
    span_deg = math.degrees(abs(unw[-1] - unw[0]))
    if span_deg > 355.0:
        return None

    seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    path_len = float(seg_lens.sum())
    arc_len = r * math.radians(span_deg)
    if not (0.72 * arc_len <= path_len <= 1.35 * arc_len):
        return None

    is_shallow = False
    err2_max, err2_mean = _two_seg_err_stats(pts)
    if 8.0 <= span_deg < 30.0:
        if r < 28.0 or arc_len < 20.0 or n < 16:
            return None
        if d_dev < 1.35:
            # Extra-strict MDL gate for very shallow large-radius curved beams/railings (d_dev in [0.95, 1.35])
            if d_dev < max(0.95, 2.6 * xres) or mres > 0.32 or xres > 0.72:
                return None
            if err2_max < max(0.32, 1.15 * xres) or err2_mean < max(0.14, 1.45 * mres):
                return None
        else:
            if d_dev < max(1.35, 2.3 * xres) or mres > 0.42 or xres > 1.05:
                return None
            if err2_max < max(0.42, 1.10 * xres) or err2_mean < max(0.18, 1.35 * mres):
                return None
        is_shallow = True
    else:
        if span_deg < 28.0:
            return None
        if r < 10.0:
            if d_dev < 1.3 or mres > 0.55 or xres > 1.25:
                return None
        elif r < 22.0:
            if d_dev < 1.8 or mres > 0.65 or xres > 1.50:
                return None
        else:
            if d_dev < max(2.2, 0.04 * chord) or mres > 0.85 or xres > 1.90:
                return None
        if err2_max < max(1.1, 1.45 * xres) and n < 24:
            return None
        if r >= 18.0 and span_deg < 90.0:
            if err2_max < max(0.65, 1.15 * xres) or err2_mean < max(0.24, 1.30 * mres):
                return None

    diffs = np.diff(unw)
    sign = 1.0 if (unw[-1] > unw[0]) else -1.0
    if float((diffs * sign >= -0.12).mean()) < (0.90 if is_shallow else 0.85):
        return None

    sweep = 1 if sign > 0 else 0
    large = 1 if span_deg > 180.0 else 0
    a0, a1 = float(unw[0]), float(unw[-1])
    arc = {
        "cx": cx,
        "cy": cy,
        "r": r,
        "a0": a0,
        "a1": a1,
        "span_deg": span_deg,
        "sweep": sweep,
        "large": large,
        "sx": cx + r * math.cos(a0),
        "sy": cy + r * math.sin(a0),
        "ex": cx + r * math.cos(a1),
        "ey": cy + r * math.sin(a1),
        "npts": n,
    }
    min_ink = 0.86 if is_shallow else 0.78
    if _verify_arc_on_ink(arc, bw_dil) < min_ink:
        return None
    return arc


def _find_corners(pts: np.ndarray, k: int = 4, thresh_deg: float = 34.0) -> list[int]:
    n = len(pts)
    if n < 2 * k + 3:
        return []
    v1 = pts[k : n - k] - pts[: n - 2 * k]
    v2 = pts[2 * k :] - pts[k : n - k]
    l1 = np.hypot(v1[:, 0], v1[:, 1])
    l2 = np.hypot(v2[:, 0], v2[:, 1])
    valid = (l1 >= 1.5) & (l2 >= 1.5)
    angles = np.zeros(n, dtype=float)
    if valid.any():
        cos_a = np.clip(
            (v1[valid, 0] * v2[valid, 0] + v1[valid, 1] * v2[valid, 1]) / (l1[valid] * l2[valid]),
            -1.0,
            1.0,
        )
        idx_v = np.flatnonzero(valid) + k
        angles[idx_v] = np.degrees(np.arccos(cos_a))
    corners: list[int] = []
    i = k
    lim = n - k
    while i < lim:
        if angles[i] >= thresh_deg:
            j = min(lim, i + k + 1)
            best = i + int(np.argmax(angles[i:j]))
            corners.append(best)
            i = best + k + 1
        else:
            i += 1
    return corners


def _classify_chain_v4(pts: np.ndarray, bw_dil: np.ndarray, closed: bool = False, depth: int = 0):
    lines_out: list[tuple[float, float, float, float]] = []
    arcs_out: list[dict[str, Any]] = []
    circles_out: list[tuple[float, float, float]] = []
    n = len(pts)
    if n < 2:
        return lines_out, arcs_out, circles_out

    if closed and n >= 8:
        fc = fit_circle_kasa(pts)
        if fc is not None:
            cx, cy, r, mres, xres = fc
            max_mres = 0.62 if r < 5.5 else 0.90
            max_xres = 1.35 if r < 5.5 else 2.10
            if 2.4 <= r <= 3000.0 and mres <= max_mres and xres <= max_xres:
                angs = np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)) % 360.0
                bins = np.zeros(12, dtype=bool)
                bins[(angs // 30).astype(int) % 12] = True
                if bins.sum() >= 10:
                    circles_out.append((cx, cy, r))
                    return lines_out, arcs_out, circles_out
            # 1-step trimmed robust Kasa fit for circles with a single crossing stub/text kink (n >= 24)
            if n >= 24 and 8.0 <= r <= 180.0 and mres <= 1.8:
                dists_r = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
                keep_k = int(round(0.88 * n))
                inlier_pts = pts[np.argsort(dists_r)[:keep_k]]
                fc2 = fit_circle_kasa(inlier_pts)
                if fc2 is not None:
                    cx2, cy2, r2, mres2, xres2 = fc2
                    if 8.0 <= r2 <= 180.0 and mres2 <= 0.72 and xres2 <= 1.55:
                        angs2 = np.degrees(np.arctan2(inlier_pts[:, 1] - cy2, inlier_pts[:, 0] - cx2)) % 360.0
                        bins2 = np.zeros(12, dtype=bool)
                        bins2[(angs2 // 30).astype(int) % 12] = True
                        if bins2.sum() >= 10:
                            circles_out.append((cx2, cy2, r2))
                            return lines_out, arcs_out, circles_out

    chord = math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1])
    d_dev = max_chord_dev(pts)

    if not closed and n >= 16 and chord >= 20.0 and d_dev >= 0.95:
        arc = _try_fit_arc_mdl_v4(pts, bw_dil)
        if arc is not None:
            arcs_out.append(arc)
            return lines_out, arcs_out, circles_out

    if not closed and chord >= 2.0 and d_dev <= 1.25:
        lines_out.append(_fit_line_lsq(pts))
        return lines_out, arcs_out, circles_out

    if not closed:
        arc = _try_fit_arc_mdl_v4(pts, bw_dil)
        if arc is not None:
            arcs_out.append(arc)
            return lines_out, arcs_out, circles_out

    if depth < 2:
        corners = _find_corners(pts, k=4, thresh_deg=34.0)
        if not corners and n >= 16:
            corners = _find_corners(pts, k=6, thresh_deg=26.0)
        if not corners and n >= 9:
            corners = _find_corners(pts, k=2, thresh_deg=48.0)
        if corners:
            if closed:
                for idx_c in range(len(corners)):
                    a = corners[idx_c]
                    b = corners[(idx_c + 1) % len(corners)]
                    sub = pts[a : b + 1] if b > a else np.vstack([pts[a:], pts[: b + 1]])
                    if len(sub) >= 2:
                        ls, acs, crs = _classify_chain_v4(sub, bw_dil, closed=False, depth=depth + 1)
                        lines_out.extend(ls)
                        arcs_out.extend(acs)
                        circles_out.extend(crs)
                return lines_out, arcs_out, circles_out
            else:
                cuts = [0] + corners + [n - 1]
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b - a >= 1:
                        ls, acs, crs = _classify_chain_v4(pts[a : b + 1], bw_dil, closed=False, depth=depth + 1)
                        lines_out.extend(ls)
                        arcs_out.extend(acs)
                        circles_out.extend(crs)
                return lines_out, arcs_out, circles_out

    poly = cv2.approxPolyDP(pts.reshape(-1, 1, 2).astype(np.float32), epsilon=1.30, closed=closed).reshape(-1, 2)
    m = len(poly)
    rng = range(m) if (closed and m >= 3) else range(m - 1)
    for i in rng:
        p0, p1 = poly[i], poly[(i + 1) % m]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 2.2:
            lines_out.append((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
    return lines_out, arcs_out, circles_out


def _detect_dot_tick_circles_v4(gray: np.ndarray) -> list[tuple[float, float, float]]:
    """Detect filled CAD crossing dot-tick circles (r=2.0..3.8px, e.g. DIMBLK=DOT).

    Uses close3 -> 5x5-disk open to erase all 1-3px straight strokes, then enforces exact 4-diagonal
    radial symmetry (min_diag_r >= 2.35px rules out plain '+' junctions and 45-deg ticks!) plus
    white diagonal moat + thin exiting cardinal dimension rays.
    """
    H, W = gray.shape
    ink_d = (gray < 192).astype(np.uint8)
    ink_c = cv2.morphologyEx(ink_d, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(ink_c, cv2.MORPH_OPEN, k5)
    ncc, _labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)

    diag4 = np.radians([45.0, 135.0, 225.0, 315.0])
    card4 = np.radians([0.0, 90.0, 180.0, 270.0])
    ring16 = np.radians(np.arange(0.0, 360.0, 22.5))
    dots: list[tuple[float, float, float]] = []

    for cid in range(1, ncc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if not (27 <= area <= 95 and 5 <= bw <= 12 and 5 <= bh <= 12):
            continue
        ar = bw / max(1.0, float(bh))
        if not (0.60 <= ar <= 1.65):
            continue
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
        ix, iy = int(round(cx)), int(round(cy))
        if ix < 12 or ix >= W - 12 or iy < 12 or iy >= H - 12:
            continue
        # Must be a genuinely filled (or nearly filled) disk center, ruling out hollow corners/text!
        if int((gray[iy - 1 : iy + 2, ix - 1 : ix + 2] < 160).sum()) < 7:
            continue
        # Start walk at d=1.5px to skip any 1px white pinhole right at the center of thick small rings!
        r_d = []
        for a in diag4:
            ca, sa = math.cos(a), math.sin(a)
            r_hit = 0.0
            white_run = 0
            for d in np.linspace(1.5, 5.5, 17):
                if gray[int(round(cy + d * sa)), int(round(cx + d * ca))] < 190:
                    r_hit = d
                    white_run = 0
                else:
                    white_run += 1
                    if r_hit > 0.0 or white_run >= 2:
                        break
            r_d.append(r_hit)
        if min(r_d) < 2.65 or max(r_d) > 4.4 or (max(r_d) - min(r_d)) > 1.25:
            continue
        r_edge = float(np.mean(r_d))
        r_moat = r_edge + 1.8
        dxs = np.clip(np.round(cx + r_moat * np.cos(diag4)).astype(int), 0, W - 1)
        dys = np.clip(np.round(cy + r_moat * np.sin(diag4)).astype(int), 0, H - 1)
        if not np.all(gray[dys, dxs] > 200):
            continue
        oxs = np.clip(np.round(cx + r_moat * np.cos(ring16)).astype(int), 0, W - 1)
        oys = np.clip(np.round(cy + r_moat * np.sin(ring16)).astype(int), 0, H - 1)
        if float((gray[oys, oxs] > 190).mean()) < 0.70:
            continue
        r_est = max(2.0, r_edge - 0.80)
        rxs = np.clip(np.round(cx + r_est * np.cos(ring16)).astype(int), 0, W - 1)
        rys = np.clip(np.round(cy + r_est * np.sin(ring16)).astype(int), 0, H - 1)
        if float((gray[rys, rxs] < 180).mean()) < 0.85:
            continue
        # Verify 16-angle outer edge circularity (rules out thick-tick blobs & wall corners!)
        r16 = []
        for a in ring16:
            ca, sa = math.cos(a), math.sin(a)
            rh = 0.0
            for d in np.linspace(1.5, 5.5, 17):
                if gray[int(round(cy + d * sa)), int(round(cx + d * ca))] < 190:
                    rh = d
                elif rh > 0.0:
                    break
            r16.append(rh)
        if float(np.percentile(r16, 25)) < 2.70:
            continue
        # At least 2 thin cardinal dimension rays exiting (max stroke width <= 3px rules out thick walls/rebar!)
        ray_ok = 0
        ray_too_thick = False
        for a in card4:
            ca, sa = math.cos(a), math.sin(a)
            hits = 0
            for d in range(int(round(r_edge + 1)), int(round(r_edge + 6))):
                px, py = int(round(cx + d * ca)), int(round(cy + d * sa))
                if (gray[py - 1 : py + 2, px - 1 : px + 2] < 185).any():
                    hits += 1
            if hits >= 4:
                ray_ok += 1
                d0 = r_edge + 3.0
                px, py = cx + d0 * ca, cy + d0 * sa
                nx, ny = -sa, ca
                w_hits = sum(
                    1
                    for k in (-2, -1, 0, 1, 2)
                    if gray[int(round(py + k * ny)), int(round(px + k * nx))] < 160
                )
                if w_hits > 3:
                    ray_too_thick = True
                    break
        if ray_too_thick or ray_ok < 2:
            continue
        dots.append((cx, cy, r_est))
    return dots


def _trace_chains_v4(g, bw_dil: np.ndarray):
    """Pair opposite tangent-aligned edges FIRST (with k=10 smoothing for tilted lines),
    then fuse nearby-junction opposite stubs, then prune remaining dead-end spurs."""
    H, W = bw_dil.shape
    deg = dict(g.degree())
    edges = []
    for s, e, _k, data in g.edges(keys=True, data=True):
        pts_rc = data["pts"]
        if len(pts_rc) < 2:
            continue
        pts = np.column_stack([pts_rc[:, 1], pts_rc[:, 0]]).astype(float)
        if s != e:
            os_rc, oe_rc = g.nodes[s]["o"], g.nodes[e]["o"]
            ps = np.array([float(os_rc[1]), float(os_rc[0])])
            pe = np.array([float(oe_rc[1]), float(oe_rc[0])])
            if math.hypot(pts[0, 0] - pe[0], pts[0, 1] - pe[1]) < math.hypot(pts[0, 0] - ps[0], pts[0, 1] - ps[1]):
                pts = pts[::-1].copy()
            if math.hypot(pts[0, 0] - ps[0], pts[0, 1] - ps[1]) <= 4.0:
                pts = np.vstack([ps, pts])
            if math.hypot(pts[-1, 0] - pe[0], pts[-1, 1] - pe[1]) <= 4.0:
                pts = np.vstack([pts, pe])
        edges.append({"id": len(edges), "s": s, "e": e, "pts": pts, "closed": (s == e)})

    node_inc = collections.defaultdict(list)
    for ed in edges:
        if ed["closed"]:
            continue
        pts = ed["pts"]
        n = len(pts)
        k_s = min(n - 1, 10 if n >= 16 else 6)
        vs = pts[k_s] - pts[0]
        ls = math.hypot(vs[0], vs[1])
        if ls > 1e-6:
            node_inc[ed["s"]].append((ed["id"], 0, vs / ls, n))
        k_e = max(0, n - 1 - (10 if n >= 16 else 6))
        ve = pts[k_e] - pts[-1]
        le = math.hypot(ve[0], ve[1])
        if le > 1e-6:
            node_inc[ed["e"]].append((ed["id"], 1, ve / le, n))

    pair_next: dict[tuple[int, int], tuple[int, int]] = {}
    for _node, inc in node_inc.items():
        if len(inc) < 2:
            continue
        cand_pairs = []
        for i in range(len(inc)):
            e1, _end1, v1, n1 = inc[i]
            for j in range(i + 1, len(inc)):
                e2, _end2, v2, n2 = inc[j]
                if e1 == e2:
                    continue
                dot = float(v1[0] * v2[0] + v1[1] * v2[1])
                thresh = -0.925 if (n1 <= 8 and n2 <= 8) else -0.955
                if dot <= thresh:
                    cand_pairs.append((dot, i, j))
        cand_pairs.sort()
        used_inc: set[int] = set()
        for _dot, i, j in cand_pairs:
            if i in used_inc or j in used_inc:
                continue
            used_inc.add(i)
            used_inc.add(j)
            e1, end1, _, _ = inc[i]
            e2, end2, _, _ = inc[j]
            pair_next[(e1, end1)] = (e2, end2)
            pair_next[(e2, end2)] = (e1, end1)

    visited = [False] * len(edges)
    chains = []
    for ed in edges:
        if ed["closed"]:
            visited[ed["id"]] = True
            chains.append((ed["pts"], True))

    stubs: list[dict[str, Any]] = []
    for ed in edges:
        eid = ed["id"]
        if visited[eid]:
            continue
        for start_end in (0, 1):
            if (eid, start_end) not in pair_next:
                cur_e = eid
                enter_end = start_end
                pts_list = []
                used_eids = []
                while not visited[cur_e]:
                    visited[cur_e] = True
                    used_eids.append(cur_e)
                    p = edges[cur_e]["pts"]
                    seg = p if enter_end == 0 else p[::-1]
                    pts_list.append(seg if not pts_list else seg[1:])
                    exit_end = 1 - enter_end
                    nxt = pair_next.get((cur_e, exit_end))
                    if nxt is None:
                        break
                    cur_e, enter_end = nxt
                full_pts = np.vstack(pts_list)
                if len(used_eids) == 1:
                    e0 = edges[used_eids[0]]
                    s, e = e0["s"], e0["e"]
                    ds, de = deg.get(s, 0), deg.get(e, 0)
                    chord = math.hypot(full_pts[-1, 0] - full_pts[0, 0], full_pts[-1, 1] - full_pts[0, 1])
                    is_spur = (ds == 1 and de >= 3) or (de == 1 and ds >= 3)
                    if is_spur and 1.3 <= chord <= 8.0:
                        if (enter_end == 0 and ds >= 3) or (enter_end == 1 and de >= 3):
                            anchor, tip = full_pts[0], full_pts[-1]
                        else:
                            anchor, tip = full_pts[-1], full_pts[0]
                        vec = tip - anchor
                        vl = math.hypot(vec[0], vec[1])
                        if vl > 1e-6:
                            stubs.append({"anchor": anchor, "tip": tip, "u": vec / vl, "chord": chord, "pts": full_pts})
                        break
                    if is_spur and chord < 1.3:
                        break
                    if ds >= 3 and de >= 3 and chord < 3.8:
                        break
                chains.append((full_pts, False))
                break

    fused_ticks: list[tuple[float, float, float, float]] = []
    if stubs:
        cell = 8.0
        grid: dict[tuple[int, int], list[int]] = {}
        for idx, st in enumerate(stubs):
            gx, gy = int(st["anchor"][0] // cell), int(st["anchor"][1] // cell)
            grid.setdefault((gx, gy), []).append(idx)
        cand_pairs = []
        for idx, a in enumerate(stubs):
            gx, gy = int(a["anchor"][0] // cell), int(a["anchor"][1] // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for jdx in grid.get((gx + dx, gy + dy), ()):
                        if jdx <= idx:
                            continue
                        b = stubs[jdx]
                        d_anc = math.hypot(a["anchor"][0] - b["anchor"][0], a["anchor"][1] - b["anchor"][1])
                        if d_anc > 5.5:
                            continue
                        dot = float(a["u"][0] * b["u"][0] + a["u"][1] * b["u"][1])
                        if dot > -0.84:
                            continue
                        tip_vec = b["tip"] - a["tip"]
                        tot_L = math.hypot(tip_vec[0], tip_vec[1])
                        if not (4.2 <= tot_L <= 14.5):
                            continue
                        tu = tip_vec / tot_L
                        da_perp = abs((a["anchor"][0] - a["tip"][0]) * tu[1] - (a["anchor"][1] - a["tip"][1]) * tu[0])
                        db_perp = abs((b["anchor"][0] - a["tip"][0]) * tu[1] - (b["anchor"][1] - a["tip"][1]) * tu[0])
                        if max(da_perp, db_perp) > 1.60:
                            continue
                        ta = (a["anchor"][0] - a["tip"][0]) * tu[0] + (a["anchor"][1] - a["tip"][1]) * tu[1]
                        tb = (b["anchor"][0] - a["tip"][0]) * tu[0] + (b["anchor"][1] - a["tip"][1]) * tu[1]
                        if not (0.5 <= ta <= tot_L - 0.5 and 0.5 <= tb <= tot_L - 0.5):
                            continue
                        ns = max(5, int(math.ceil(tot_L)) + 1)
                        xs = np.clip(np.round(np.linspace(a["tip"][0], b["tip"][0], ns)).astype(int), 0, W - 1)
                        ys = np.clip(np.round(np.linspace(a["tip"][1], b["tip"][1], ns)).astype(int), 0, H - 1)
                        if float(bw_dil[ys, xs].mean()) < 0.88:
                            continue
                        score = max(da_perp, db_perp) + 0.35 * d_anc + (1.0 + dot) * 4.0
                        cand_pairs.append((score, idx, jdx))
        cand_pairs.sort()
        used_s = [False] * len(stubs)
        for _sc, idx, jdx in cand_pairs:
            if used_s[idx] or used_s[jdx]:
                continue
            used_s[idx] = used_s[jdx] = True
            a, b = stubs[idx], stubs[jdx]
            fused_ticks.append((float(a["tip"][0]), float(a["tip"][1]), float(b["tip"][0]), float(b["tip"][1])))
        for idx, st in enumerate(stubs):
            if not used_s[idx] and st["chord"] >= 6.0:
                chains.append((st["pts"], False))

    for ed in edges:
        eid = ed["id"]
        if visited[eid]:
            continue
        cur_e = eid
        enter_end = 0
        pts_list = []
        while not visited[cur_e]:
            visited[cur_e] = True
            p = edges[cur_e]["pts"]
            seg = p if enter_end == 0 else p[::-1]
            pts_list.append(seg if not pts_list else seg[1:])
            exit_end = 1 - enter_end
            nxt = pair_next.get((cur_e, exit_end))
            if nxt is None:
                break
            cur_e, enter_end = nxt
        full_pts = np.vstack(pts_list)
        is_loop = math.hypot(full_pts[0, 0] - full_pts[-1, 0], full_pts[0, 1] - full_pts[-1, 1]) <= 4.0
        chains.append((full_pts, is_loop))
    return chains, fused_ticks


def _detect_crossing_diag_ticks_v4(
    gray: np.ndarray, tmask_b: np.ndarray, lines: list[tuple[float, float, float, float]]
) -> list[tuple[float, float, float, float]]:
    """Band-subtracted 4-quadrant 45/135-deg CAD dimension tick detector at perpendicular crossings.

    Subtracting the exact measured core stroke bands of both crossing lines isolates the 4 open
    quadrants cleanly: plain '+' junctions are empty, dot-ticks fill all 4 quadrants, while true
    45/135-deg dimension ticks fill ONLY one opposite pair of quadrants and terminate into white space.
    Achieves ~100% precision across architectural and structural drawings!
    """
    H, W = gray.shape
    segs = []
    for x1, y1, x2, y2 in lines:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 5.0:
            continue
        segs.append((x1, y1, x2, y2, dx / L, dy / L, L, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))

    cell = 64.0
    grid: dict[tuple[int, int], list[int]] = {}
    for i, s in enumerate(segs):
        gx0, gy0 = int((s[7] - 5) // cell), int((s[8] - 5) // cell)
        gx1, gy1 = int((s[9] + 5) // cell), int((s[10] + 5) // cell)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                grid.setdefault((gx, gy), []).append(i)

    seen_pairs: set[tuple[int, int]] = set()
    crossings = []
    for bucket in grid.values():
        nb = len(bucket)
        if nb < 2:
            continue
        for a_i in range(nb):
            i = bucket[a_i]
            ax1, ay1, ax2, ay2, ux1, uy1, L1, bx0, by0, bx1, by1 = segs[i]
            for b_i in range(a_i + 1, nb):
                j = bucket[b_i]
                key = (i, j) if i < j else (j, i)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                cx1, cy1, cx2, cy2, ux2, uy2, L2, dx0, dy0, dx1, dy1 = segs[j]
                if bx1 + 5 < dx0 or dx1 + 5 < bx0 or by1 + 5 < dy0 or dy1 + 5 < by0:
                    continue
                if abs(ux1 * ux2 + uy1 * uy2) > 0.10:
                    continue
                det = ux1 * (-uy2) - uy1 * (-ux2)
                if abs(det) < 0.9:
                    continue
                rx, ry = cx1 - ax1, cy1 - ay1
                t1 = (rx * (-uy2) - ry * (-ux2)) / det
                t2 = (ux1 * ry - uy1 * rx) / det
                if -5.0 <= t1 <= L1 + 5.0 and -5.0 <= t2 <= L2 + 5.0:
                    px, py = ax1 + t1 * ux1, ay1 + t1 * uy1
                    if 12 <= px < W - 12 and 12 <= py < H - 12:
                        crossings.append((px, py, ux1, uy1, ux2, uy2))

    R = 8
    oy, ox = np.mgrid[-R : R + 1, -R : R + 1]
    ds_prof = np.linspace(-2.5, 2.5, 21)
    c_grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    ticks: list[tuple[float, float, float, float]] = []

    def refine_line(px: float, py: float, ux: float, uy: float):
        nx, ny = -uy, ux
        offsets = []
        ws = []
        for side in (-6.0, 6.0):
            bx, by = px + side * ux, py + side * uy
            xs = bx + ds_prof * nx
            ys = by + ds_prof * ny
            x0 = np.floor(xs).astype(int)
            y0 = np.floor(ys).astype(int)
            fx = xs - x0
            fy = ys - y0
            vals = (
                gray[y0, x0] * (1.0 - fx) * (1.0 - fy)
                + gray[y0, x0 + 1] * fx * (1.0 - fy)
                + gray[y0 + 1, x0] * (1.0 - fx) * fy
                + gray[y0 + 1, x0 + 1] * fx * fy
            )
            dark_w = np.maximum(0.0, 180.0 - vals)
            s_w = float(dark_w.sum())
            if s_w < 60.0:
                continue
            off = float((ds_prof * dark_w).sum() / s_w)
            offsets.append(off)
            core = vals < 125.0
            if core.any():
                c_ds = ds_prof[core] - off
                ws.append(max(abs(float(c_ds.min())), abs(float(c_ds.max()))) + 0.15)
            else:
                ws.append(0.65)
        return (float(np.mean(offsets)) if offsets else 0.0), (max(ws) if ws else 0.8)

    for px, py, ux1, uy1, ux2, uy2 in crossings:
        ix0, iy0 = int(round(px)), int(round(py))
        if tmask_b[iy0, ix0]:
            continue
        # Ultra-fast early reject on diagonal corner pixels (includes 1-2px offsets for tiny 3.5-5px CAD ticks!)
        if min(
            int(gray[iy0 - 2, ix0 - 2]),
            int(gray[iy0 - 2, ix0 + 2]),
            int(gray[iy0 + 2, ix0 - 2]),
            int(gray[iy0 + 2, ix0 + 2]),
            int(gray[iy0 - 3, ix0 - 3]),
            int(gray[iy0 - 3, ix0 + 3]),
            int(gray[iy0 + 3, ix0 - 3]),
            int(gray[iy0 + 3, ix0 + 3]),
            int(gray[iy0 - 1, ix0 - 2]),
            int(gray[iy0 + 1, ix0 + 2]),
            int(gray[iy0 - 2, ix0 + 1]),
            int(gray[iy0 + 2, ix0 - 1]),
        ) >= 185:
            continue

        gx, gy = int(px // 5.0), int(py // 5.0)
        dup = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ex, ey in c_grid.get((gx + dx, gy + dy), ()):
                    if math.hypot(px - ex, py - ey) < 4.5:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if dup:
            continue

        off1, w1 = refine_line(px, py, ux1, uy1)
        off2, w2 = refine_line(px, py, ux2, uy2)
        if max(w1, w2) > 1.85:
            continue
        px_r = px + off1 * (-uy1) + off2 * (-uy2)
        py_r = py + off1 * ux1 + off2 * ux2
        if not (12 <= px_r < W - 12 and 12 <= py_r < H - 12):
            continue
        ix, iy = int(round(px_r)), int(round(py_r))

        dx_m = (ix + ox) - px_r
        dy_m = (iy + oy) - py_r
        c1 = dx_m * ux1 + dy_m * uy1
        c2 = dx_m * ux2 + dy_m * uy2
        rad = np.hypot(c1, c2)

        patch = gray[iy - R : iy + R + 1, ix - R : ix + R + 1]
        tm_patch = tmask_b[iy - R : iy + R + 1, ix - R : ix + R + 1]
        dark = (patch < 120) & (~tm_patch)
        b1 = max(0.95, w1 + 0.30)
        b2 = max(0.95, w2 + 0.30)
        band1 = np.abs(c2) <= b1
        band2 = np.abs(c1) <= b2
        open_q = (~band1) & (~band2) & (rad <= 7.8)

        q_pp = dark & open_q & (c1 > 0) & (c2 > 0)
        q_mm = dark & open_q & (c1 < 0) & (c2 < 0)
        q_pm = dark & open_q & (c1 > 0) & (c2 < 0)
        q_mp = dark & open_q & (c1 < 0) & (c2 > 0)

        n_pp, n_mm, n_pm, n_mp = int(q_pp.sum()), int(q_mm.sum()), int(q_pm.sum()), int(q_mp.sum())

        best = None
        for qa, qb, na, nb, o_other in (
            (q_pp, q_mm, n_pp, n_mm, n_pm + n_mp),
            (q_pm, q_mp, n_pm, n_mp, n_pp + n_mm),
        ):
            if na >= 1 and nb >= 1 and o_other == 0:
                ya, xa = np.nonzero(qa)
                yb, xb = np.nonzero(qb)
                pa = np.column_stack([ix - R + xa, iy - R + ya]).astype(float)
                pb = np.column_stack([ix - R + xb, iy - R + yb]).astype(float)
                ra = np.hypot(pa[:, 0] - px_r, pa[:, 1] - py_r)
                rb = np.hypot(pb[:, 0] - px_r, pb[:, 1] - py_r)
                rmax_a, rmax_b = float(ra.max()), float(rb.max())
                if min(rmax_a, rmax_b) < 1.35 or abs(rmax_a - rmax_b) > 2.2:
                    continue
                p1, p2 = pa[int(np.argmax(ra))], pb[int(np.argmax(rb))]
                tot = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if not (2.8 <= tot <= 15.5):
                    continue
                vx, vy = (p2[0] - p1[0]) / tot, (p2[1] - p1[1]) / tot
                if abs((px_r - p1[0]) * vy - (py_r - p1[1]) * vx) > 1.25:
                    continue
                all_p = np.vstack([pa, pb])
                if float(np.abs((all_p[:, 0] - p1[0]) * vy - (all_p[:, 1] - p1[1]) * vx).max()) > 1.55:
                    continue
                cos_u1 = abs(vx * ux1 + vy * uy1)
                if not (0.56 <= cos_u1 <= 0.84):
                    continue
                if tot < 4.0 and (int(patch[qa].min()) > 95 or int(patch[qb].min()) > 95):
                    continue
                e1x, e1y = int(round(p1[0] - 1.8 * vx)), int(round(p1[1] - 1.8 * vy))
                e2x, e2y = int(round(p2[0] + 1.8 * vx)), int(round(p2[1] + 1.8 * vy))
                if gray[e1y, e1x] < 195 or gray[e2y, e2x] < 195:
                    continue
                if int(patch[qa].min()) > 130 or int(patch[qb].min()) > 130:
                    continue
                best = (float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]))
                break
        if best is not None:
            c_grid.setdefault((gx, gy), []).append((px_r, py_r))
            ticks.append(best)
    return ticks


def _stitch_arcs_and_circles_v4(
    arcs: list[dict[str, Any]],
    circles: list[tuple[float, float, float]],
    bw_dil: np.ndarray,
    extra_circles: list[tuple[float, float, float]] | None = None,
):
    H, W = bw_dil.shape
    used = [False] * len(arcs)
    final_circles = list(circles)
    final_arcs: list[dict[str, Any]] = []
    order = sorted(range(len(arcs)), key=lambda i: -arcs[i]["npts"])
    for idx in order:
        if used[idx]:
            continue
        base = arcs[idx]
        group = [base]
        used[idx] = True
        cx, cy, r = base["cx"], base["cy"], base["r"]
        tol_c = max(2.8, 0.08 * r)
        tol_r = max(2.2, 0.08 * r)
        for j in order:
            if used[j]:
                continue
            b = arcs[j]
            if math.hypot(b["cx"] - cx, b["cy"] - cy) <= tol_c and abs(b["r"] - r) <= tol_r:
                group.append(b)
                used[j] = True
        wsum = sum(g["npts"] for g in group)
        mcx = sum(g["cx"] * g["npts"] for g in group) / wsum
        mcy = sum(g["cy"] * g["npts"] for g in group) / wsum
        mr = sum(g["r"] * g["npts"] for g in group) / wsum
        occ = np.zeros(360, dtype=bool)
        for g in group:
            d0 = math.degrees(g["a0"])
            d1 = math.degrees(g["a1"])
            for deg in np.linspace(d0, d1, max(2, int(abs(d1 - d0)) + 1)):
                occ[int(round(deg)) % 360] = True
        ring_angs = np.radians(np.arange(0, 360, 5))
        rxs = np.clip(np.round(mcx + mr * np.cos(ring_angs)).astype(int), 0, W - 1)
        rys = np.clip(np.round(mcy + mr * np.sin(ring_angs)).astype(int), 0, H - 1)
        ring_hits = bw_dil[rys, rxs]
        ring_ink = float(ring_hits.mean())
        # Compute max contiguous angular gap (in degrees) on the full 360-deg ring ink!
        max_ang_gap = 0
        if not ring_hits.all():
            doubled = np.concatenate([ring_hits, ring_hits])
            run = 0
            for v in doubled:
                if not v:
                    run += 1
                    if run > max_ang_gap:
                        max_ang_gap = run
                else:
                    run = 0
            max_ang_gap = min(72, max_ang_gap) * 5
        occ_deg = int(occ.sum())
        if (occ_deg >= 270 and ring_ink >= 0.85) or (mr >= 7.5 and occ_deg >= 145 and ring_ink >= 0.90 and max_ang_gap <= 15):
            final_circles.append((mcx, mcy, mr))
            continue
        if len(group) == 1:
            final_arcs.append(base)
            continue
        closed_occ = occ.copy()
        for deg in range(360):
            if not occ[deg]:
                if any(occ[(deg - k) % 360] for k in range(1, 7)) and any(occ[(deg + k) % 360] for k in range(1, 7)):
                    rad = math.radians(deg)
                    px = min(W - 1, max(0, int(round(mcx + mr * math.cos(rad)))))
                    py = min(H - 1, max(0, int(round(mcy + mr * math.sin(rad)))))
                    if bw_dil[py, px]:
                        closed_occ[deg] = True
        occ = closed_occ
        if int(occ.sum()) >= 310:
            final_circles.append((mcx, mcy, mr))
        else:
            z = int(np.argmin(occ))
            in_run = False
            rs = 0
            rlen = 0
            runs = []
            for k in range(360):
                d = (z + k) % 360
                if occ[d] and not in_run:
                    in_run = True
                    rs = d
                    rlen = 1
                elif occ[d] and in_run:
                    rlen += 1
                elif not occ[d] and in_run:
                    runs.append((rs, rlen))
                    in_run = False
            if in_run:
                runs.append((rs, rlen))
            for rs, rlen in runs:
                if rlen < 12:
                    continue
                if rlen < 25 and mr < 28.0:
                    continue
                a0 = math.radians(rs)
                a1 = math.radians(rs + rlen)
                cand = {
                    "cx": mcx,
                    "cy": mcy,
                    "r": mr,
                    "a0": a0,
                    "a1": a1,
                    "span_deg": float(rlen),
                    "sweep": 1,
                    "large": 1 if rlen > 180 else 0,
                    "sx": mcx + mr * math.cos(a0),
                    "sy": mcy + mr * math.sin(a0),
                    "ex": mcx + mr * math.cos(a1),
                    "ey": mcy + mr * math.sin(a1),
                    "npts": wsum,
                }
                if _verify_arc_on_ink(cand, bw_dil) >= 0.78:
                    final_arcs.append(cand)

    uniq_c: list[tuple[float, float, float]] = []
    for cx, cy, r in sorted(final_circles, key=lambda c: -c[2]):
        if any(math.hypot(cx - u[0], cy - u[1]) < max(3.0, 0.1 * r) and abs(r - u[2]) < max(2.5, 0.1 * r) for u in uniq_c):
            continue
        ring_angs = np.radians(np.arange(0, 360, 6))
        rxs = np.clip(np.round(cx + r * np.cos(ring_angs)).astype(int), 0, W - 1)
        rys = np.clip(np.round(cy + r * np.sin(ring_angs)).astype(int), 0, H - 1)
        if float(bw_dil[rys, rxs].mean()) >= 0.80:
            uniq_c.append((cx, cy, r))

    if extra_circles:
        for cx, cy, r in extra_circles:
            if any(math.hypot(cx - u[0], cy - u[1]) < max(2.8, 0.2 * max(r, u[2])) and abs(r - u[2]) < max(2.0, 0.25 * max(r, u[2])) for u in uniq_c):
                continue
            uniq_c.append((cx, cy, r))

    return final_arcs, uniq_c


def _line_has_continuous_ink(
    p1: tuple[float, float],
    p2: tuple[float, float],
    mask: np.ndarray,
    min_cov: float = 0.90,
    max_white_run: int = 2,
) -> bool:
    H, W = mask.shape
    L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if L <= 1.2:
        return True
    n = max(3, int(math.ceil(L)) + 1)
    xs = np.clip(np.round(np.linspace(p1[0], p2[0], n)).astype(int), 0, W - 1)
    ys = np.clip(np.round(np.linspace(p1[1], p2[1], n)).astype(int), 0, H - 1)
    ok = mask[ys, xs]
    if float(ok.mean()) < min_cov:
        return False
    if ok.all():
        return True
    run = 0
    for v in ok:
        if v:
            run = 0
        else:
            run += 1
            if run > max_white_run:
                return False
    return True


def _seg_tls_stats(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float, float, float]:
    """Exact continuous 1D line-segment sufficient statistics (W, mx, my, Cxx, Cxy, Cyy) for TLS."""
    dx, dy = x2 - x1, y2 - y1
    W = math.hypot(dx, dy)
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    inv12 = W / 12.0
    return (W, mx, my, inv12 * dx * dx, inv12 * dx * dy, inv12 * dy * dy)


def _merge_tls_stats(
    sa: tuple[float, float, float, float, float, float],
    sb: tuple[float, float, float, float, float, float],
) -> tuple[tuple[float, float, float, float, float, float], float, float]:
    """Exact Chan parallel-axis covariance merge -> returns (merged_stats, jux, juy) with zero drift!"""
    wa, mxa, mya, cxxa, cxya, cyya = sa
    wb, mxb, myb, cxxb, cxyb, cyyb = sb
    w = wa + wb
    dmx, dmy = mxb - mxa, myb - mya
    mx = mxa + (wb / w) * dmx
    my = mya + (wb / w) * dmy
    fac = (wa * wb) / w
    cxx = cxxa + cxxb + fac * dmx * dmx
    cxy = cxya + cxyb + fac * dmx * dmy
    cyy = cyya + cyyb + fac * dmy * dmy
    theta = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    return (w, mx, my, cxx, cxy, cyy), math.cos(theta), math.sin(theta)


def _merge_collinear_v4(
    lines: list[tuple[float, float, float, float]],
    bw_dil: np.ndarray,
    valid_mask: np.ndarray,
) -> list[tuple[float, float, float, float]]:
    """Parallel-safe exact continuous-segment TLS collinear merging with 2D (angle, rho) spatial hashing.

    - Uses exact Chan parallel-axis covariance merging over segment integrals so repeated collinear merges
      NEVER accumulate sawtooth tilt bias from crossing 45-deg ticks over 1000-4000px CAD spans!
    - Overlapping parallel segments (overlap > 3px) require strict perp offset <= 0.85px so 1.5-2px
      parallel double-lines (windows/fixtures/rebar) are NEVER swallowed!
    - End-to-end collinear segments allow perp offset <= 1.35px relative to their joint TLS axis.
    """
    segs: list[list[float]] = []
    seg_stats: list[tuple[float, float, float, float, float, float]] = []
    for x1, y1, x2, y2 in lines:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 2.2:
            continue
        ang = math.atan2(y2 - y1, x2 - x1) % math.pi
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        rho = 0.5 * ((x1 * nx + y1 * ny) + (x2 * nx + y2 * ny))
        segs.append([x1, y1, x2, y2, L, ang, rho])
        seg_stats.append(_seg_tls_stats(x1, y1, x2, y2))

    used = [False] * len(segs)
    order = sorted(range(len(segs)), key=lambda i: -segs[i][4])
    # Exact 2D hash using each angle bin's FIXED reference normal (nxb, nyb) — zero origin-lever-arm miss!
    RHO_CELL = 16.0
    bin_nx = [(-math.sin(math.radians(a))) for a in range(180)]
    bin_ny = [math.cos(math.radians(a)) for a in range(180)]
    by_ang_rho: dict[tuple[int, int], list[int]] = {}
    for i in order:
        x1, y1, x2, y2, _L, ang, _ = segs[i]
        ab = int(round(math.degrees(ang))) % 180
        nxb, nyb = bin_nx[ab], bin_ny[ab]
        rb = int(math.floor((0.5 * ((x1 + x2) * nxb + (y1 + y2) * nyb)) / RHO_CELL))
        by_ang_rho.setdefault((ab, rb), []).append(i)

    merged: list[tuple[float, float, float, float]] = []
    for idx in order:
        if used[idx]:
            continue
        ax1, ay1, ax2, ay2, aL, aang, _ = segs[idx]
        astat = seg_stats[idx]
        used[idx] = True
        changed = True
        while changed:
            changed = False
            b0 = int(round(math.degrees(aang))) % 180
            ux, uy = math.cos(aang), math.sin(aang)
            nx, ny = -uy, ux
            at0, at1 = ax1 * ux + ay1 * uy, ax2 * ux + ay2 * uy
            if at0 > at1:
                ax1, ay1, ax2, ay2 = ax2, ay2, ax1, ay1
                at0, at1 = at1, at0
            arho = 0.5 * ((ax1 * nx + ay1 * ny) + (ax2 * nx + ay2 * ny))
            cands = []
            # Project extended segment A onto each candidate bin's fixed normal so zero touching/nearby segs are missed!
            ex1, ey1 = ax1 - 50.0 * ux, ay1 - 50.0 * uy
            ex2, ey2 = ax2 + 50.0 * ux, ay2 + 50.0 * uy
            for db in (-3, -2, -1, 0, 1, 2, 3):
                bb = (b0 + db) % 180
                nxb, nyb = bin_nx[bb], bin_ny[bb]
                r1 = ex1 * nxb + ey1 * nyb
                r2 = ex2 * nxb + ey2 * nyb
                # Margin covers max half-length * sin(0.5 deg) of any candidate seg whose midpoint is hashed in bb
                pad_r = 24.0 if db == 0 else 48.0
                rlo = int(math.floor((min(r1, r2) - pad_r) / RHO_CELL))
                rhi = int(math.floor((max(r1, r2) + pad_r) / RHO_CELL))
                for rb in range(rlo, rhi + 1):
                    cands.extend(by_ang_rho.get((bb, rb), ()))

            for j in cands:
                if used[j]:
                    continue
                bx1, by1, bx2, by2, bL, bang, _ = segs[j]
                da = abs(aang - bang)
                da = min(da, math.pi - da)
                max_da = min(math.radians(3.4), max(math.radians(1.1), math.atan2(1.45, min(aL, bL))))
                if da > max_da:
                    continue

                bt0, bt1 = bx1 * ux + by1 * uy, bx2 * ux + by2 * uy
                if bt0 > bt1:
                    bx1, by1, bx2, by2 = bx2, by2, bx1, by1
                    bt0, bt1 = bt1, bt0
                gap = max(0.0, max(bt0 - at1, at0 - bt1))
                overlap = max(0.0, min(at1, bt1) - max(at0, bt0))

                if gap > 48.0:
                    continue
                if gap > 14.0 and (min(aL, bL) < 40.0 or max(aL, bL) < 120.0):
                    continue

                d_b1 = abs(bx1 * nx + by1 * ny - arho)
                d_b2 = abs(bx2 * nx + by2 * ny - arho)
                if max(d_b1, d_b2) > 3.2:
                    continue

                nstat, jux, juy = _merge_tls_stats(astat, seg_stats[j])
                jnx, jny = -juy, jux
                jrho = nstat[1] * jnx + nstat[2] * jny

                max_p = max(
                    abs(ax1 * jnx + ay1 * jny - jrho),
                    abs(ax2 * jnx + ay2 * jny - jrho),
                    abs(bx1 * jnx + by1 * jny - jrho),
                    abs(bx2 * jnx + by2 * jny - jrho),
                )
                perp_tol = 0.85 if overlap > 3.0 else 1.35
                if max_p > perp_tol:
                    continue

                if gap > 1.2:
                    if bt0 > at1:
                        bp1, bp2 = (ax2, ay2), (bx1, by1)
                    else:
                        bp1, bp2 = (bx2, by2), (ax1, ay1)
                    if gap <= 14.0:
                        if not _line_has_continuous_ink(bp1, bp2, valid_mask, min_cov=0.88, max_white_run=2):
                            continue
                    else:
                        if not _line_has_continuous_ink(bp1, bp2, bw_dil, min_cov=0.92, max_white_run=2):
                            continue

                ts = [ax1 * jux + ay1 * juy, ax2 * jux + ay2 * juy, bx1 * jux + by1 * juy, bx2 * jux + by2 * juy]
                nt0, nt1 = min(ts), max(ts)
                ax1, ay1 = nt0 * jux + jrho * jnx, nt0 * juy + jrho * jny
                ax2, ay2 = nt1 * jux + jrho * jnx, nt1 * juy + jrho * jny
                aL = nt1 - nt0
                aang = math.atan2(ay2 - ay1, ax2 - ax1) % math.pi
                astat = nstat
                ux, uy = math.cos(aang), math.sin(aang)
                nx, ny = -uy, ux
                at0, at1 = ax1 * ux + ay1 * uy, ax2 * ux + ay2 * uy
                if at0 > at1:
                    ax1, ay1, ax2, ay2 = ax2, ay2, ax1, ay1
                    at0, at1 = at1, at0
                arho = 0.5 * ((ax1 * nx + ay1 * ny) + (ax2 * nx + ay2 * ny))
                used[j] = True
                changed = True

        if aL >= 2.2:
            merged.append((ax1, ay1, ax2, ay2))
    return merged


def _stitch_long_lines_v4(
    lines: list[tuple[float, float, float, float]],
    bw_dil: np.ndarray,
    bw_dil2: np.ndarray,
    tmask_b: np.ndarray,
    raw_ink: np.ndarray | None = None,
) -> list[tuple[float, float, float, float]]:
    """Pass 2 exact-TLS collinear stitcher ONLY for genuinely long end-to-end segments.

    Runs AFTER white-gap splitting so stitched long grid/beam/dimension lines are never re-chopped
    by 1px skeleton drift or tight per-character OCR text masks. Eliminates 0-10px micro-breaks
    that previously orphaned 1000px grid halves onto 8px ticks!
    """
    short_out: list[tuple[float, float, float, float]] = []
    long_segs: list[list[float]] = []
    long_stats: list[tuple[float, float, float, float, float, float]] = []
    for x1, y1, x2, y2 in lines:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 60.0:
            short_out.append((x1, y1, x2, y2))
        else:
            ang = math.atan2(y2 - y1, x2 - x1) % math.pi
            long_segs.append([x1, y1, x2, y2, L, ang])
            long_stats.append(_seg_tls_stats(x1, y1, x2, y2))

    if len(long_segs) < 2:
        return lines

    tmask_dil = cv2.dilate(tmask_b.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    valid_long = bw_dil | tmask_dil
    valid_micro = bw_dil2 | tmask_dil
    raw_valid_st = ((raw_ink > 0) | tmask_dil) if raw_ink is not None else None
    H_st, W_st = bw_dil.shape
    perp_st = np.array([-1.4, -0.7, 0.0, 0.7, 1.4], dtype=np.float32)

    def _tilted_has_hollow_cavity(p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        if raw_valid_st is None:
            return False
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        gL = math.hypot(dx, dy)
        if gL < 3.0:
            return False
        ang_g = math.degrees(math.atan2(abs(dy), abs(dx)))
        if not (3.0 < ang_g < 87.0):
            return False
        ux_g, uy_g = dx / gL, dy / gL
        nx_g, ny_g = -uy_g, ux_g
        ns = max(4, int(math.ceil(gL)) + 1)
        ts_g = np.linspace(0.0, 1.0, ns, dtype=np.float32)
        bxs = (p1[0] + ts_g * dx)[:, None] + perp_st[None, :] * nx_g
        bys = (p1[1] + ts_g * dy)[:, None] + perp_st[None, :] * ny_g
        ix = np.clip(np.round(bxs).astype(np.int32), 0, W_st - 1)
        iy = np.clip(np.round(bys).astype(np.int32), 0, H_st - 1)
        ok_g = raw_valid_st[iy, ix].any(axis=1)
        wrun = 0
        for v in ok_g:
            if v:
                wrun = 0
            else:
                wrun += 1
                if wrun >= 3:
                    return True
        return False

    used = [False] * len(long_segs)
    order = sorted(range(len(long_segs)), key=lambda i: -long_segs[i][4])
    stitched: list[tuple[float, float, float, float]] = []

    for idx in order:
        if used[idx]:
            continue
        ax1, ay1, ax2, ay2, aL, aang = long_segs[idx]
        astat = long_stats[idx]
        used[idx] = True
        changed = True
        while changed:
            changed = False
            ux, uy = math.cos(aang), math.sin(aang)
            nx, ny = -uy, ux
            at0, at1 = ax1 * ux + ay1 * uy, ax2 * ux + ay2 * uy
            if at0 > at1:
                ax1, ay1, ax2, ay2 = ax2, ay2, ax1, ay1
                at0, at1 = at1, at0

            for j in order:
                if used[j]:
                    continue
                bx1, by1, bx2, by2, bL, bang = long_segs[j]
                if max(aL, bL) < 160.0:
                    continue
                da = abs(aang - bang)
                da = min(da, math.pi - da)
                if da > math.radians(1.15):
                    continue
                bt0, bt1 = bx1 * ux + by1 * uy, bx2 * ux + by2 * uy
                if bt0 > bt1:
                    bx1, by1, bx2, by2 = bx2, by2, bx1, by1
                    bt0, bt1 = bt1, bt0
                overlap = max(0.0, min(at1, bt1) - max(at0, bt0))
                if overlap > 8.0:
                    continue
                gap = max(0.0, max(bt0 - at1, at0 - bt1))
                if gap > 85.0:
                    continue
                if bt0 >= at1 - 8.0:
                    fp1, fp2 = (ax2, ay2), (bx1, by1)
                else:
                    fp1, fp2 = (bx2, by2), (ax1, ay1)
                d_face = abs((fp2[0] - fp1[0]) * nx + (fp2[1] - fp1[1]) * ny)
                if d_face > 2.25:
                    continue

                nstat, jux, juy = _merge_tls_stats(astat, long_stats[j])
                jnx, jny = -juy, jux
                jrho = nstat[1] * jnx + nstat[2] * jny

                max_p = max(
                    abs(ax1 * jnx + ay1 * jny - jrho),
                    abs(ax2 * jnx + ay2 * jny - jrho),
                    abs(bx1 * jnx + by1 * jny - jrho),
                    abs(bx2 * jnx + by2 * jny - jrho),
                )
                if max_p > 2.25:
                    continue

                if gap > 1.5:
                    if gap >= 3.0 and _tilted_has_hollow_cavity(fp1, fp2):
                        continue
                    ok_ink = _line_has_continuous_ink(fp1, fp2, bw_dil, min_cov=0.90, max_white_run=2)
                    if not ok_ink:
                        if gap <= 3.2 and _line_has_continuous_ink(fp1, fp2, valid_micro, min_cov=0.92, max_white_run=2):
                            pass
                        elif gap <= 28.0 and _line_has_continuous_ink(fp1, fp2, valid_long, min_cov=0.92, max_white_run=2):
                            pass
                        else:
                            continue

                ts = [ax1 * jux + ay1 * juy, ax2 * jux + ay2 * juy, bx1 * jux + by1 * juy, bx2 * jux + by2 * juy]
                nt0, nt1 = min(ts), max(ts)
                ax1, ay1 = nt0 * jux + jrho * jnx, nt0 * juy + jrho * jny
                ax2, ay2 = nt1 * jux + jrho * jnx, nt1 * juy + jrho * jny
                aL = nt1 - nt0
                aang = math.atan2(ay2 - ay1, ax2 - ax1) % math.pi
                astat = nstat
                ux, uy = math.cos(aang), math.sin(aang)
                nx, ny = -uy, ux
                at0, at1 = ax1 * ux + ay1 * uy, ax2 * ux + ay2 * uy
                if at0 > at1:
                    ax1, ay1, ax2, ay2 = ax2, ay2, ax1, ay1
                    at0, at1 = at1, at0
                used[j] = True
                changed = True

        stitched.append((ax1, ay1, ax2, ay2))
    return short_out + stitched


def _split_lines_at_dot_circles(
    lines: list[tuple[float, float, float, float]],
    dot_circles: list[tuple[float, float, float]],
) -> list[tuple[float, float, float, float]]:
    if not dot_circles:
        return lines
    dc = np.array(dot_circles, dtype=float)
    out: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in lines:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 10.0:
            out.append((x1, y1, x2, y2))
            continue
        ux, uy = dx / L, dy / L
        bx0, bx1 = min(x1, x2) - 4.0, max(x1, x2) + 4.0
        by0, by1 = min(y1, y2) - 4.0, max(y1, y2) + 4.0
        mask = (dc[:, 0] >= bx0) & (dc[:, 0] <= bx1) & (dc[:, 1] >= by0) & (dc[:, 1] <= by1)
        if not mask.any():
            out.append((x1, y1, x2, y2))
            continue
        sub = dc[mask]
        vx = sub[:, 0] - x1
        vy = sub[:, 1] - y1
        perp = np.abs(vx * uy - vy * ux)
        t = vx * ux + vy * uy
        hits = (perp <= 2.2) & (t >= -1.0) & (t <= L + 1.0)
        if not hits.any():
            out.append((x1, y1, x2, y2))
            continue
        cuts = sorted((float(t[k] - sub[k, 2]), float(t[k] + sub[k, 2])) for k in np.flatnonzero(hits))
        cur = 0.0
        for c0, c1 in cuts:
            if c0 > cur + 2.5:
                out.append((x1 + cur * ux, y1 + cur * uy, x1 + c0 * ux, y1 + c0 * uy))
            cur = max(cur, c1)
        if L > cur + 2.5:
            out.append((x1 + cur * ux, y1 + cur * uy, x2, y2))
    return out


def _split_lines_on_white_v4(
    lines: list[tuple[float, float, float, float]],
    valid_mask: np.ndarray,
    corridor_tilted: np.ndarray,
    max_white_run: int = 3,
    raw_valid: np.ndarray | None = None,
) -> list[tuple[float, float, float, float]]:
    """Split lines on genuine white gaps. For tilted long lines (>3 deg off H/V), samples a pure
    perpendicular ±1.8px band with ZERO longitudinal dilation so staircase quantization never chops
    continuous tilted walls while genuine 4-6px hollow cross-wall cavities are cleanly preserved!"""
    H, W = valid_mask.shape
    perp_offs = np.array([-1.5, -0.75, 0.0, 0.75, 1.5], dtype=np.float32)
    out = []
    for x1, y1, x2, y2 in lines:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 5.0:
            out.append((x1, y1, x2, y2))
            continue
        ang = math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1)))
        is_tilted_long = (L >= 25.0) and (3.0 < ang < 87.0)
        n = int(math.ceil(L)) + 1
        ts = np.linspace(0.0, 1.0, n, dtype=np.float32)
        if is_tilted_long and raw_valid is not None:
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            nx, ny = -uy, ux
            bxs = (x1 + ts * (x2 - x1))[:, None] + perp_offs[None, :] * nx
            bys = (y1 + ts * (y2 - y1))[:, None] + perp_offs[None, :] * ny
            ix = np.clip(np.round(bxs).astype(np.int32), 0, W - 1)
            iy = np.clip(np.round(bys).astype(np.int32), 0, H - 1)
            ok = raw_valid[iy, ix].any(axis=1)
            w_lim = max_white_run
        else:
            mask = corridor_tilted if is_tilted_long else valid_mask
            w_lim = 4 if is_tilted_long else max_white_run
            xs = np.clip(np.round(x1 + ts * (x2 - x1)).astype(int), 0, W - 1)
            ys = np.clip(np.round(y1 + ts * (y2 - y1)).astype(int), 0, H - 1)
            ok = mask[ys, xs]
        if ok.all():
            out.append((x1, y1, x2, y2))
            continue
        i = 0
        seg_start = None
        w_run = 0
        while i < n:
            if ok[i]:
                if seg_start is None:
                    seg_start = i
                w_run = 0
            else:
                if seg_start is not None:
                    w_run += 1
                    if w_run >= w_lim:
                        seg_end = i - w_run
                        if seg_end - seg_start >= 2:
                            t0, t1 = ts[seg_start], ts[seg_end]
                            sx1, sy1 = x1 + t0 * (x2 - x1), y1 + t0 * (y2 - y1)
                            sx2, sy2 = x1 + t1 * (x2 - x1), y1 + t1 * (y2 - y1)
                            if math.hypot(sx2 - sx1, sy2 - sy1) >= 2.5:
                                out.append((sx1, sy1, sx2, sy2))
                        seg_start = None
                        w_run = 0
            i += 1
        if seg_start is not None:
            seg_end = n - 1 - w_run
            if seg_end - seg_start >= 2:
                t0, t1 = ts[seg_start], ts[seg_end]
                sx1, sy1 = x1 + t0 * (x2 - x1), y1 + t0 * (y2 - y1)
                sx2, sy2 = x1 + t1 * (x2 - x1), y1 + t1 * (y2 - y1)
                if math.hypot(sx2 - sx1, sy2 - sy1) >= 2.5:
                    out.append((sx1, sy1, sx2, sy2))
    return out


def _l0_prune_v4(lines, verified_ticks, arcs, circles, shape_hw: tuple[int, int]):
    """Dual-thickness L0 pruning: keeps global cov_thick fuzz suppression while protecting verified ticks."""
    H, W = shape_hw
    cov_curve = np.zeros((H, W), dtype=np.uint8)
    cov_thick = np.zeros((H, W), dtype=np.uint8)
    cov_dir = [np.zeros((H, W), dtype=np.uint8) for _ in range(4)]

    for cx, cy, r in circles:
        rad = max(1, int(round(r)))
        cv2.circle(cov_curve, (int(round(cx)), int(round(cy))), rad, 1, thickness=2)
        cv2.circle(cov_thick, (int(round(cx)), int(round(cy))), rad, 1, thickness=3)

    kept_arcs = []
    for a in sorted(arcs, key=lambda x: -x["r"] * x["span_deg"]):
        angs = np.linspace(a["a0"], a["a1"], max(12, int(a["r"] * math.radians(a["span_deg"])) + 2))
        xs = np.clip(np.round(a["cx"] + a["r"] * np.cos(angs)).astype(int), 0, W - 1)
        ys = np.clip(np.round(a["cy"] + a["r"] * np.sin(angs)).astype(int), 0, H - 1)
        uncov = cov_curve[ys, xs] == 0
        if uncov.mean() < 0.25 and uncov.sum() < 4:
            continue
        kept_arcs.append(a)
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(cov_curve, [pts], False, 1, thickness=2)
        cv2.polylines(cov_thick, [pts], False, 1, thickness=3)

    def dir_bin(x1, y1, x2, y2):
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        return int(((ang + 22.5) % 180.0) // 45.0)

    # Process normal lines longest-first, then verified crossing ticks (deduped against same-dir cov_dir[b]!)
    tagged = [(l, False) for l in lines] + [(t, True) for t in verified_ticks]
    kept_lines = []
    for (x1, y1, x2, y2), is_tick in sorted(
        tagged, key=lambda it: (0 if not it[1] else 1, -math.hypot(it[0][2] - it[0][0], it[0][3] - it[0][1]))
    ):
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 2.2:
            continue
        b = dir_bin(x1, y1, x2, y2)
        n = max(4, int(math.ceil(L)) + 1)
        xs = np.clip(np.round(np.linspace(x1, x2, n)).astype(int), 0, W - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, n)).astype(int), 0, H - 1)
        same_cov = (cov_dir[b][ys, xs] > 0) | (cov_curve[ys, xs] > 0)
        uncov_same_frac = float((~same_cov).mean())
        uncov_same_px = int((~same_cov).sum())
        if L < 25.0:
            if uncov_same_frac < (0.35 if is_tick else 0.28) or uncov_same_px < 2:
                continue
        else:
            if uncov_same_frac < 0.10 and uncov_same_px < 4:
                continue
        if (not is_tick) and L < 7.0:
            uncov_thick_px = int((cov_thick[ys, xs] == 0).sum())
            if uncov_thick_px < 3:
                continue
        kept_lines.append((x1, y1, x2, y2))
        p0 = (int(round(x1)), int(round(y1)))
        p1 = (int(round(x2)), int(round(y2)))
        cv2.line(cov_dir[b], p0, p1, 1, thickness=2)
        if L >= 8.0:
            cv2.line(cov_thick, p0, p1, 1, thickness=3)

    return kept_lines, kept_arcs, circles


def _sample_line_pts(x1: float, y1: float, x2: float, y2: float, step: float = 2.0) -> np.ndarray:
    L = math.hypot(x2 - x1, y2 - y1)
    n = max(3, int(round(L / step)) + 1)
    ts = np.linspace(0.0, 1.0, n, dtype=np.float64)
    return np.column_stack([x1 + ts * (x2 - x1), y1 + ts * (y2 - y1)])


def _recover_circles_from_polylines_v4(
    lines: list[tuple[float, float, float, float]],
    circles: list[tuple[float, float, float]],
    bw_dil: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float]]]:
    """Recover CAD circles (e.g. text-clipped/crossed axis bubbles) that fragmented into polygonal chord loops."""
    H, W = bw_dil.shape
    cands = []
    for idx, (x1, y1, x2, y2) in enumerate(lines):
        L = math.hypot(x2 - x1, y2 - y1)
        if 3.5 <= L <= 58.0:
            cands.append((idx, x1, y1, x2, y2, L, math.atan2(y2 - y1, x2 - x1)))
    if len(cands) < 6:
        return lines, circles

    # Build smooth turning endpoint adjacency (turn in 8..58 deg, endpoint gap <= 4.5px)
    cell = 12.0
    ep_grid: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
    for ci, (_idx, x1, y1, x2, y2, _L, _a) in enumerate(cands):
        for ei, (ex, ey) in ((0, (x1, y1)), (1, (x2, y2))):
            ep_grid.setdefault((int(ex // cell), int(ey // cell)), []).append((ci, ei, ex, ey))

    adj: dict[int, set[int]] = {ci: set() for ci in range(len(cands))}
    for ci, (_idx, x1, y1, x2, y2, _L, _a) in enumerate(cands):
        for ei, (ex, ey, ox, oy) in ((0, (x1, y1, x2, y2)), (1, (x2, y2, x1, y1))):
            gx, gy = int(ex // cell), int(ey // cell)
            vx1, vy1 = ex - ox, ey - oy  # incoming direction into shared vertex
            l1 = math.hypot(vx1, vy1)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for cj, ej, fx, fy in ep_grid.get((gx + dx, gy + dy), ()):
                        if cj <= ci:
                            continue
                        if math.hypot(ex - fx, ey - fy) > 4.5:
                            continue
                        _, bx1, by1, bx2, by2, _, _ = cands[cj]
                        fox, foy = (bx2, by2) if ej == 0 else (bx1, by1)
                        vx2, vy2 = fox - fx, foy - fy  # outgoing direction from shared vertex
                        l2 = math.hypot(vx2, vy2)
                        if l1 < 1e-6 or l2 < 1e-6:
                            continue
                        cos_t = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (l1 * l2)))
                        turn = math.degrees(math.acos(cos_t))
                        if 8.0 <= turn <= 58.0:
                            adj[ci].add(cj)
                            adj[cj].add(ci)

    visited: set[int] = set()
    removed_line_idxs: set[int] = set()
    new_circles = list(circles)

    for ci in range(len(cands)):
        if ci in visited or not adj[ci]:
            continue
        comp = []
        q = [ci]
        visited.add(ci)
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) < 6:
            continue
        pts_list = [_sample_line_pts(cands[u][1], cands[u][2], cands[u][3], cands[u][4], 2.0) for u in comp]
        pts = np.vstack(pts_list)
        fc = fit_circle_kasa(pts)
        if fc is None:
            continue
        cx, cy, r, mres, xres = fc
        if not (10.0 <= r <= 125.0):
            continue
        if mres > 1.2 or xres > 2.8:
            # 1-step trimmed refit in case 1 stray chord attached
            ds = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
            inliers = pts[ds <= 2.2]
            if len(inliers) < 20:
                continue
            fc2 = fit_circle_kasa(inliers)
            if fc2 is None:
                continue
            cx, cy, r, mres, xres = fc2
        if not (10.0 <= r <= 125.0 and mres <= 0.85 and xres <= 2.0):
            continue
        # Verify >= 8/12 angular bins covered by inlier chords and full ring ink on valid_mask
        inlier_comp = []
        bins = np.zeros(12, dtype=bool)
        for u in comp:
            idx_l, x1, y1, x2, y2, _L, _a = cands[u]
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if (
                abs(math.hypot(x1 - cx, y1 - cy) - r) <= 2.4
                and abs(math.hypot(x2 - cx, y2 - cy) - r) <= 2.4
                and abs(math.hypot(mx - cx, my - cy) - r) <= 2.4
            ):
                inlier_comp.append(idx_l)
                for px, py in ((x1, y1), (mx, my), (x2, y2)):
                    ang_d = math.degrees(math.atan2(py - cy, px - cx)) % 360.0
                    bins[int(ang_d // 30) % 12] = True
        if len(inlier_comp) < 6 or int(bins.sum()) < 8:
            continue
        ring_angs = np.radians(np.arange(0, 360, 5))
        rxs = np.clip(np.round(cx + r * np.cos(ring_angs)).astype(int), 0, W - 1)
        rys = np.clip(np.round(cy + r * np.sin(ring_angs)).astype(int), 0, H - 1)
        if float(valid_mask[rys, rxs].mean()) < 0.84 or float(bw_dil[rys, rxs].mean()) < 0.58:
            continue
        # Deduplicate against existing circles
        if not any(math.hypot(cx - u[0], cy - u[1]) < max(3.0, 0.12 * r) and abs(r - u[2]) < max(2.5, 0.12 * r) for u in new_circles):
            new_circles.append((float(cx), float(cy), float(r)))
        removed_line_idxs.update(inlier_comp)

    if not removed_line_idxs:
        return lines, circles
    kept_lines = [l for i, l in enumerate(lines) if i not in removed_line_idxs]
    return kept_lines, new_circles


def _recover_large_arcs_v4(
    lines: list[tuple[float, float, float, float]],
    arcs: list[dict[str, Any]],
    bw_dil: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]]]:
    """Recover large-radius CAD arcs (`r >= 22px`) fragmented into polyline chords or split across beam/grid crossings.

    Pass 1 (Contiguous Turning Polylines): replaces smooth monotonic turning polylines (e.g. shallow
    large-radius curved balconies/railings split by approxPolyDP) with single verified circular arcs.
    Pass 2 (Cross-Gap Co-Circular Aggregation): links non-axis chord segments + existing arcs across
    beam/column/text crossings using the exact co-circular chord-bisector tangent invariant, fits a
    global sub-pixel circle `(cx, cy, r)`, and emits EACH individual contiguous span as an exact ARC!
    """
    H, W = bw_dil.shape
    cur_lines = list(lines)
    cur_arcs = list(arcs)

    def _make_arc_from_pts(cx: float, cy: float, r: float, pts_seq: np.ndarray) -> dict[str, Any] | None:
        angs = np.arctan2(pts_seq[:, 1] - cy, pts_seq[:, 0] - cx)
        unw = np.unwrap(angs)
        span_deg = math.degrees(abs(unw[-1] - unw[0]))
        if not (3.5 <= span_deg <= 345.0):
            return None
        sign = 1.0 if (unw[-1] > unw[0]) else -1.0
        diffs = np.diff(unw)
        if len(diffs) > 0 and float((diffs * sign >= -0.15).mean()) < 0.85:
            return None
        a0, a1 = float(unw[0]), float(unw[-1])
        return {
            "cx": float(cx),
            "cy": float(cy),
            "r": float(r),
            "a0": a0,
            "a1": a1,
            "span_deg": float(span_deg),
            "sweep": 1 if sign > 0 else 0,
            "large": 1 if span_deg > 180.0 else 0,
            "sx": float(cx + r * math.cos(a0)),
            "sy": float(cy + r * math.sin(a0)),
            "ex": float(cx + r * math.cos(a1)),
            "ey": float(cy + r * math.sin(a1)),
            "npts": int(len(pts_seq)),
        }

    def _arc_already_exists(cand: dict[str, Any], pool: list[dict[str, Any]]) -> bool:
        """Reject duplicate arcs overlapping an already-recovered arc on the same circle."""
        cx_c, cy_c, r_c = float(cand["cx"]), float(cand["cy"]), float(cand["r"])
        a0_c, a1_c = float(cand["a0"]), float(cand["a1"])
        sp_c = max(1e-3, float(cand["span_deg"]))
        c_lo, c_hi = (a0_c, a1_c) if a0_c <= a1_c else (a1_c, a0_c)
        for a in pool:
            ar = float(a["r"])
            rmax = max(r_c, ar)
            if math.hypot(cx_c - float(a["cx"]), cy_c - float(a["cy"])) > max(4.5, 0.04 * rmax):
                continue
            # Keep radius tolerance strictly <= 2.4px so concentric double-line beam rails (Δr = 4..10px)
            # are NEVER mistaken for duplicates of each other!
            if abs(r_c - ar) > 2.4:
                continue
            aa0, aa1 = float(a["a0"]), float(a["a1"])
            a_lo, a_hi = (aa0, aa1) if aa0 <= aa1 else (aa1, aa0)
            sp_a = max(1e-3, float(a["span_deg"]))
            best_ov = 0.0
            for k_sh in (-2.0 * math.pi, 0.0, 2.0 * math.pi):
                ov = max(0.0, min(c_hi, a_hi + k_sh) - max(c_lo, a_lo + k_sh))
                if ov > best_ov:
                    best_ov = ov
            if math.degrees(best_ov) >= 0.35 * min(sp_c, sp_a):
                return True
        return False

    confirmed_circles: list[tuple[float, float, float]] = []

    def _register_confirmed_circle(cx: float, cy: float, r: float) -> None:
        if not (35.0 <= r <= 650.0):
            return
        for ucx, ucy, ur in confirmed_circles:
            if math.hypot(cx - ucx, cy - ucy) <= max(8.0, 0.05 * max(r, ur)) and abs(r - ur) <= max(2.8, 0.025 * max(r, ur)):
                return
        confirmed_circles.append((float(cx), float(cy), float(r)))

    # --- Pass 1: Contiguous Smooth Turning Polylines -> Single Smooth Arc ---
    p1_cands = []
    for idx, (x1, y1, x2, y2) in enumerate(cur_lines):
        L = math.hypot(x2 - x1, y2 - y1)
        if 5.5 <= L <= 135.0:
            p1_cands.append((idx, x1, y1, x2, y2, L))

    if len(p1_cands) >= 2:
        cell = 10.0
        ep_map: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
        for ci, (_idx, x1, y1, x2, y2, _L) in enumerate(p1_cands):
            for ei, (ex, ey) in ((0, (x1, y1)), (1, (x2, y2))):
                ep_map.setdefault((int(ex // cell), int(ey // cell)), []).append((ci, ei, ex, ey))

        # Best single smooth turning neighbor per endpoint: (ci, ei) -> (cj, ej, turn_signed_deg)
        best_next: dict[tuple[int, int], tuple[int, int, float]] = {}
        for ci, (_idx, x1, y1, x2, y2, L1) in enumerate(p1_cands):
            for ei, (ex, ey, ox, oy) in ((0, (x1, y1, x2, y2)), (1, (x2, y2, x1, y1))):
                vx1, vy1 = ex - ox, ey - oy  # incoming vector
                gx, gy = int(ex // cell), int(ey // cell)
                best = None
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for cj, ej, fx, fy in ep_map.get((gx + dx, gy + dy), ()):
                            if cj == ci:
                                continue
                            d_ep = math.hypot(ex - fx, ey - fy)
                            if d_ep > 3.5:
                                continue
                            _, bx1, by1, bx2, by2, L2 = p1_cands[cj]
                            fox, foy = (bx2, by2) if ej == 0 else (bx1, by1)
                            vx2, vy2 = fox - fx, foy - fy  # outgoing vector
                            cross = vx1 * vy2 - vy1 * vx2
                            dot = vx1 * vx2 + vy1 * vy2
                            ang_s = math.degrees(math.atan2(cross, dot))
                            if 1.8 <= abs(ang_s) <= 40.0:
                                sc = d_ep + 0.05 * abs(ang_s)
                                if best is None or sc < best[0]:
                                    best = (sc, cj, ej, ang_s)
                if best is not None:
                    best_next[(ci, ei)] = (best[1], best[2], best[3])

        # Trace maximal monotonic-turning chains
        used_p1: set[int] = set()
        rm_p1: set[int] = set()
        for ci in range(len(p1_cands)):
            if ci in used_p1:
                continue
            # Start from an endpoint that has a smooth continuation
            has0 = (ci, 0) in best_next
            has1 = (ci, 1) in best_next
            if not (has0 or has1):
                continue
            # Trace forward from end 1 and backward from end 0 with consistent turn sign
            chain = [(ci, 0, 1)]  # (cidx, start_end, finish_end)
            used_local = {ci}
            turn_sign = 0.0

            def _extend(cur_c: int, exit_e: int, reverse: bool):
                nonlocal turn_sign
                out_list = []
                while True:
                    nxt = best_next.get((cur_c, exit_e))
                    if nxt is None:
                        break
                    nc, ne, ang_s = nxt
                    if nc in used_local or nc in used_p1:
                        break
                    eff_ang = -ang_s if reverse else ang_s
                    if turn_sign == 0.0:
                        turn_sign = 1.0 if eff_ang > 0 else -1.0
                    elif eff_ang * turn_sign <= 0.0:
                        break
                    # Also require mutual smoothness check (not a sharp T-junction)
                    other_e = 1 - ne
                    out_list.append((nc, ne, other_e) if not reverse else (nc, other_e, ne))
                    used_local.add(nc)
                    cur_c, exit_e = nc, other_e
                return out_list

            fwd = _extend(ci, 1, reverse=False)
            bwd = _extend(ci, 0, reverse=True)
            full_chain = list(reversed(bwd)) + chain + fwd
            # Strictly require >= 3 turning segments in Pass 1 so 2-segment V-openings / breaklines
            # are NEVER falsely converted into circular arcs!
            if len(full_chain) < 3:
                continue
            # Sample ordered points along full_chain
            pts_seq_list = []
            for c_i, s_e, f_e in full_chain:
                _, x1, y1, x2, y2, _L = p1_cands[c_i]
                sx, sy = (x1, y1) if s_e == 0 else (x2, y2)
                ex, ey = (x2, y2) if f_e == 1 else (x1, y1)
                pts_seq_list.append(_sample_line_pts(sx, sy, ex, ey, 2.0))
            pts_seq = np.vstack(pts_seq_list)
            d_dev = max_chord_dev(pts_seq)
            if d_dev < 2.0:
                continue
            fc = fit_circle_kasa(pts_seq)
            if fc is None:
                continue
            cx, cy, r, mres, xres = fc
            if not (22.0 <= r <= 2500.0 and mres <= 0.50 and xres <= 1.25):
                continue
            arc = _make_arc_from_pts(cx, cy, r, pts_seq)
            if arc is None or arc["span_deg"] < 6.0 or r * math.radians(arc["span_deg"]) < 26.0:
                continue
            if _verify_arc_on_ink(arc, bw_dil) < 0.87:
                continue
            if _arc_already_exists(arc, cur_arcs):
                continue
            cur_arcs.append(arc)
            if arc["span_deg"] >= 14.0:
                _register_confirmed_circle(cx, cy, r)
            for c_i, _, _ in full_chain:
                used_p1.add(c_i)
                rm_p1.add(p1_cands[c_i][0])

        if rm_p1:
            cur_lines = [l for i, l in enumerate(cur_lines) if i not in rm_p1]

    # --- Pass 2: Cross-Gap Co-Circular Large-Arc Aggregation -> Individual Span Arcs ---
    # Estimate dominant orthogonal plan axes so straight axis beams/walls are never absorbed!
    ang_hist = np.zeros(180, dtype=float)
    for x1, y1, x2, y2 in cur_lines:
        L = math.hypot(x2 - x1, y2 - y1)
        if L >= 65.0:
            a = int(round(math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0)) % 180
            ang_hist[a] += L
    theta0 = float(np.argmax(ang_hist)) if ang_hist.max() > 0 else 0.0
    theta1 = (theta0 + 90.0) % 180.0

    def _adiff(a: float, b: float) -> float:
        d = abs(a - b) % 180.0
        return min(d, 180.0 - d)

    # Nodes: both remaining non-axis lines (`8..140px`) AND existing large arcs (`r >= 22px`)
    # Each node has two oriented ends: end0 = (x, y, tx_out, ty_out), end1 = (x, y, tx_out, ty_out)
    # where (tx_out, ty_out) points OUTWARD beyond the endpoint along the curve!
    nodes: list[dict[str, Any]] = []
    for idx, (x1, y1, x2, y2) in enumerate(cur_lines):
        L = math.hypot(x2 - x1, y2 - y1)
        if not (8.0 <= L <= 140.0):
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        if min(_adiff(ang, theta0), _adiff(ang, theta1)) <= 3.2:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nodes.append({
            "kind": "line",
            "idx": idx,
            "ends": [(x1, y1, -ux, -uy), (x2, y2, ux, uy)],
            "pts": _sample_line_pts(x1, y1, x2, y2, 2.5),
            "L": L,
        })
    for aidx, a in enumerate(cur_arcs):
        r = float(a["r"])
        if r < 22.0 or float(a["span_deg"]) < 5.0:
            continue
        cx, cy, a0, a1 = float(a["cx"]), float(a["cy"]), float(a["a0"]), float(a["a1"])
        sgn = 1.0 if a1 >= a0 else -1.0
        # Outward tangent at a0 is opposite sweep; at a1 is along sweep
        t0x, t0y = sgn * math.sin(a0), -sgn * math.cos(a0)
        t1x, t1y = -sgn * math.sin(a1), sgn * math.cos(a1)
        n_s = max(5, min(25, int(round(r * math.radians(a["span_deg"]) / 3.0))))
        angs = np.linspace(a0, a1, n_s)
        pts_a = np.column_stack([cx + r * np.cos(angs), cy + r * np.sin(angs)])
        nodes.append({
            "kind": "arc",
            "idx": aidx,
            "ends": [(a["sx"], a["sy"], t0x, t0y), (a["ex"], a["ey"], t1x, t1y)],
            "pts": pts_a,
            "L": r * math.radians(a["span_deg"]),
        })

    if len(nodes) >= 2:
        # Spatial grid of node endpoints (cell = 34px for max_gap = 32px)
        cell2 = 34.0
        ngrid: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for ni, nd in enumerate(nodes):
            for ei, (ex, ey, _, _) in enumerate(nd["ends"]):
                ngrid.setdefault((int(ex // cell2), int(ey // cell2)), []).append((ni, ei))

        best_link: dict[tuple[int, int], tuple[int, int, float, float]] = {}
        for ni, nd in enumerate(nodes):
            for ei, (ex, ey, tx1, ty1) in enumerate(nd["ends"]):
                gx, gy = int(ex // cell2), int(ey // cell2)
                best = None
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for nj, ej in ngrid.get((gx + dx, gy + dy), ()):
                            if nj == ni:
                                continue
                            fx, fy, tx2_out, ty2_out = nodes[nj]["ends"][ej]
                            gap = math.hypot(fx - ex, fy - ey)
                            if gap > 36.0:
                                continue
                            # Incoming vector into nj along chain is (-tx2_out, -ty2_out)
                            vx2, vy2 = -tx2_out, -ty2_out
                            # Turn from end_i outward tangent (tx1, ty1) to node_j forward tangent (vx2, vy2)
                            turn_rad = math.atan2(tx1 * vy2 - ty1 * vx2, tx1 * vx2 + ty1 * vy2)
                            turn_deg = math.degrees(turn_rad)
                            if not (2.0 <= abs(turn_deg) <= 48.0):
                                continue
                            if gap >= 3.0:
                                # Forward-projection guard: NEVER jump sideways across a 6px parallel double-beam rail!
                                cx_g, cy_g = (fx - ex) / gap, (fy - ey) / gap
                                if (cx_g * tx1 + cy_g * ty1) < 0.72 or (cx_g * vx2 + cy_g * vy2) < 0.72:
                                    continue
                                # Exact co-circular chord-bisector check!
                                a_i = math.degrees(math.atan2(tx1 * cy_g - ty1 * cx_g, tx1 * cx_g + ty1 * cy_g))
                                a_j = math.degrees(math.atan2(cx_g * vy2 - cy_g * vx2, cx_g * vx2 + cy_g * vy2))
                                # Both half-angles must have SAME sign as turn_deg and be approximately equal!
                                if a_i * turn_deg <= 0.0 or a_j * turn_deg <= 0.0:
                                    continue
                                if abs(a_i - a_j) > 6.5:
                                    continue
                                sc = 3.0 * abs(a_i - a_j) + 0.25 * gap
                            else:
                                sc = 0.25 * gap
                            if best is None or sc < best[0]:
                                best = (sc, nj, ej, turn_deg, gap)
                if best is not None:
                    best_link[(ni, ei)] = (best[1], best[2], best[3], best[4])

        # Keep mutual/consistent links and trace monotonic co-circular chains
        used_n: set[int] = set()
        rm_p2: set[int] = set()
        for ni in sorted(range(len(nodes)), key=lambda k: (0 if nodes[k]["kind"] == "arc" else 1, -nodes[k]["L"])):
            if ni in used_n:
                continue
            if (ni, 0) not in best_link and (ni, 1) not in best_link:
                continue
            used_loc = {ni}
            tsign = 0.0

            def _trace(cur_n: int, exit_e: int, rev: bool):
                nonlocal tsign
                res_seq = []
                while True:
                    lk = best_link.get((cur_n, exit_e))
                    if lk is None:
                        break
                    nn, ne, tdeg, gap = lk
                    if nn in used_loc or nn in used_n:
                        break
                    # Check mutual preference if gap > 4px
                    if gap > 4.0:
                        back = best_link.get((nn, ne))
                        if back is None or back[0] != cur_n:
                            break
                    eff = -tdeg if rev else tdeg
                    if tsign == 0.0:
                        tsign = 1.0 if eff > 0 else -1.0
                    elif eff * tsign <= 0.0:
                        break
                    other_e = 1 - ne
                    res_seq.append((nn, ne, other_e, gap) if not rev else (nn, other_e, ne, gap))
                    used_loc.add(nn)
                    cur_n, exit_e = nn, other_e
                return res_seq

            fwd = _trace(ni, 1, rev=False)
            bwd = _trace(ni, 0, rev=True)
            chain_n = [(x[0], x[1], x[2]) for x in reversed(bwd)] + [(ni, 0, 1)] + [(x[0], x[1], x[2]) for x in fwd]
            if len(chain_n) < 2:
                continue
            if not any(nodes[k]["kind"] == "line" for k, _, _ in chain_n):
                continue

            # Assemble ordered points for global circle fit
            all_pts = []
            for nk, se, fe in chain_n:
                p_arr = nodes[nk]["pts"]
                all_pts.append(p_arr if se == 0 else p_arr[::-1])
            pts_cat = np.vstack(all_pts)
            if max_chord_dev(pts_cat) < 2.6:
                continue
            fc = fit_circle_kasa(pts_cat)
            if fc is None:
                continue
            cx, cy, r, mres, xres = fc
            # 1-step piece-level inlier pruning
            inlier_chain = []
            for nk, se, fe in chain_n:
                p_arr = nodes[nk]["pts"]
                ds = np.abs(np.hypot(p_arr[:, 0] - cx, p_arr[:, 1] - cy) - r)
                if float(ds.mean()) <= 0.85 and float(ds.max()) <= 1.85:
                    inlier_chain.append((nk, se, fe))
            # Only accept Pass 2 when >= 3 pieces (or >= 1 verified large arc `r >= 55px` + >= 1 line)
            # confirm the circle, protecting `r ~ 40px` double-leaf door swing arcs from hinge-stub absorption!
            has_large_arc_seed = any(nodes[nk]["kind"] == "arc" and float(cur_arcs[nodes[nk]["idx"]]["r"]) >= 55.0 for nk, _, _ in inlier_chain)
            if len(inlier_chain) < 3 and not has_large_arc_seed:
                continue
            pts_in = np.vstack([nodes[nk]["pts"] if se == 0 else nodes[nk]["pts"][::-1] for nk, se, fe in inlier_chain])
            fc2 = fit_circle_kasa(pts_in)
            if fc2 is None:
                continue
            cx, cy, r, mres, xres = fc2
            if not (22.0 <= r <= 1500.0 and mres <= 0.60 and xres <= 1.45):
                continue
            if max_chord_dev(pts_in) < 2.8:
                continue
            # Check total angular span >= 11 deg
            angs_in = np.unwrap(np.arctan2(pts_in[:, 1] - cy, pts_in[:, 0] - cx))
            tot_span_in = math.degrees(abs(angs_in[-1] - angs_in[0]))
            if tot_span_in < 11.0:
                continue

            # Emit individual span ARCs for each contiguous run of line pieces (splitting at cross-beam gaps > 4px!)
            emitted_any = False
            run_lines: list[tuple[int, int, int]] = []

            def _flush_line_run(run: list[tuple[int, int, int]]):
                nonlocal emitted_any
                if not run:
                    return
                r_pts = np.vstack([nodes[nk]["pts"] if se == 0 else nodes[nk]["pts"][::-1] for nk, se, fe in run])
                sub_arc = _make_arc_from_pts(cx, cy, r, r_pts)
                if sub_arc is None or r * math.radians(sub_arc["span_deg"]) < 8.0:
                    return
                if _verify_arc_on_ink(sub_arc, bw_dil) < 0.84:
                    return
                if _arc_already_exists(sub_arc, cur_arcs):
                    return
                cur_arcs.append(sub_arc)
                emitted_any = True
                for nk, _, _ in run:
                    rm_p2.add(nodes[nk]["idx"])

            for nk, se, fe in inlier_chain:
                if nodes[nk]["kind"] == "arc":
                    _flush_line_run(run_lines)
                    run_lines = []
                    continue
                if run_lines:
                    prev_nk, _pse, prev_fe = run_lines[-1]
                    px, py = nodes[prev_nk]["ends"][prev_fe][:2]
                    qx, qy = nodes[nk]["ends"][se][:2]
                    if math.hypot(qx - px, qy - py) > 4.0:
                        _flush_line_run(run_lines)
                        run_lines = []
                run_lines.append((nk, se, fe))
            _flush_line_run(run_lines)
            if emitted_any:
                if tot_span_in >= 14.0:
                    _register_confirmed_circle(cx, cy, r)
                for nk, _, _ in inlier_chain:
                    used_n.add(nk)

        if rm_p2:
            cur_lines = [l for i, l in enumerate(cur_lines) if i not in rm_p2]

    # --- Pass 2b: Global Co-Circular Span Sweep & Concentric Twin-Rail Curved Beam Recovery ---
    # Also seed from any circle already corroborated by >= 2 existing co-circular large arcs (r >= 35px)
    large_existing = [a for a in cur_arcs if 35.0 <= float(a["r"]) <= 650.0 and float(a["span_deg"]) >= 6.0]
    used_le: set[int] = set()
    for i, ai in enumerate(large_existing):
        if i in used_le:
            continue
        grp = [i]
        for j in range(i + 1, len(large_existing)):
            if j in used_le:
                continue
            aj = large_existing[j]
            rmax = max(float(ai["r"]), float(aj["r"]))
            if math.hypot(ai["cx"] - aj["cx"], ai["cy"] - aj["cy"]) <= max(8.0, 0.06 * rmax) and abs(ai["r"] - aj["r"]) <= max(3.0, 0.03 * rmax):
                grp.append(j)
        if len(grp) >= 2:
            ws = [float(large_existing[k]["r"]) * math.radians(float(large_existing[k]["span_deg"])) for k in grp]
            tot_w = sum(ws) + 1e-6
            mcx = sum(float(large_existing[k]["cx"]) * w for k, w in zip(grp, ws)) / tot_w
            mcy = sum(float(large_existing[k]["cy"]) * w for k, w in zip(grp, ws)) / tot_w
            mr = sum(float(large_existing[k]["r"]) * w for k, w in zip(grp, ws)) / tot_w
            if sum(float(large_existing[k]["span_deg"]) for k in grp) >= 16.0:
                _register_confirmed_circle(mcx, mcy, mr)
            for k in grp:
                used_le.add(k)

    def _sweep_circle_spans(cx: float, cy: float, r: float, rm_set: set[int]) -> int:
        """Collect all remaining chord segments lying on confirmed circle (cx, cy, r) and emit span arcs."""
        # Collect angular intervals of already-existing arcs on this circle (for axis-apex safety gating)
        exist_angs: list[tuple[float, float]] = []
        for a in cur_arcs:
            if math.hypot(float(a["cx"]) - cx, float(a["cy"]) - cy) <= max(9.0, 0.07 * r) and abs(float(a["r"]) - r) <= max(3.5, 0.04 * r):
                aa0, aa1 = float(a["a0"]), float(a["a1"])
                exist_angs.append((min(aa0, aa1), max(aa0, aa1)))

        def _ang_dist_to_existing(ang_rad: float) -> float:
            if not exist_angs:
                return 0.0
            best = 180.0
            for lo, hi in exist_angs:
                for k_sh in (-2.0 * math.pi, 0.0, 2.0 * math.pi):
                    a_s = ang_rad + k_sh
                    if lo <= a_s <= hi:
                        return 0.0
                    d = min(abs(a_s - lo), abs(a_s - hi))
                    best = min(best, math.degrees(d))
            return best

        hits: list[tuple[float, int, float, float, float, float, float, float, float]] = []
        max_L = min(135.0, 0.78 * r)
        for idx, (x1, y1, x2, y2) in enumerate(cur_lines):
            if idx in rm_set:
                continue
            L = math.hypot(x2 - x1, y2 - y1)
            if not (7.0 <= L <= max_L):
                continue
            r1 = math.hypot(x1 - cx, y1 - cy)
            r2 = math.hypot(x2 - cx, y2 - cy)
            if abs(r1 - r) > 1.55 or abs(r2 - r) > 1.55:
                continue
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            rm = math.hypot(mx - cx, my - cy)
            sag = r - math.sqrt(max(0.0, r * r - 0.25 * L * L))
            if abs(rm - (r - sag)) > 1.35:
                continue
            # Check chord direction matches tangent at midpoint angle
            ang_m = math.atan2(my - cy, mx - cx)
            tx, ty = -math.sin(ang_m), math.cos(ang_m)
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            if abs(ux * tx + uy * ty) < math.cos(math.radians(8.5)):
                continue
            # Guard straight axis beams: allow near-axis apex chords ONLY if short & near confirmed curve arcs
            lang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
            if min(_adiff(lang, theta0), _adiff(lang, theta1)) <= 2.5:
                if L > min(95.0, 0.45 * r) or (exist_angs and _ang_dist_to_existing(ang_m) > 36.0):
                    continue
            # Orient endpoints in increasing CCW angle order
            a1 = math.atan2(y1 - cy, x1 - cx)
            a2 = math.atan2(y2 - cy, x2 - cx)
            da = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
            if da < 0.0:
                x1, y1, x2, y2 = x2, y2, x1, y1
                a1, a2 = a2, a1
                da = -da
            if da <= 1e-4 or math.degrees(da) > 95.0:
                continue
            hits.append((a1 % (2.0 * math.pi), idx, x1, y1, x2, y2, a1, da, sag))

        if not hits:
            return 0
        hits.sort(key=lambda h: h[0])

        # Group contiguous runs along the circle (endpoint gap <= 4.5px)
        runs: list[list[tuple[float, int, float, float, float, float, float, float, float]]] = []
        for h in hits:
            if not runs:
                runs.append([h])
            else:
                prev = runs[-1][-1]
                if math.hypot(h[2] - prev[4], h[3] - prev[5]) <= 4.5:
                    runs[-1].append(h)
                else:
                    runs.append([h])
        # Wrap-around merge if last run touches first run across +/-pi
        if len(runs) >= 2 and math.hypot(runs[0][0][2] - runs[-1][-1][4], runs[0][0][3] - runs[-1][-1][5]) <= 4.5:
            runs[0] = runs[-1] + runs[0]
            runs.pop()

        added = 0
        for run in runs:
            tot_da = sum(h[7] for h in run)
            arc_len = r * tot_da
            if arc_len < 12.0 or math.degrees(tot_da) < 3.5:
                continue
            # Single straight-chord span must exhibit real bow/sagitta with dark ink at the true curved apex!
            if len(run) == 1:
                _ak, _idx, x1, y1, x2, y2, a1_r, da_r, sag = run[0]
                min_sag = 0.20 if r >= 85.0 else 0.42
                if sag < min_sag or arc_len < 16.0:
                    continue
                if sag < 0.42:
                    if abs(math.hypot(x1 - cx, y1 - cy) - r) > 1.25 or abs(math.hypot(x2 - cx, y2 - cy) - r) > 1.25:
                        continue
                amid = a1_r + 0.5 * da_r
                ax_m = min(W - 1, max(0, int(round(cx + r * math.cos(amid)))))
                ay_m = min(H - 1, max(0, int(round(cy + r * math.sin(amid)))))
                if not bw_dil[ay_m, ax_m]:
                    continue
            a_start = run[0][6]
            a_end = a_start + tot_da
            span_deg = math.degrees(tot_da)
            cand = {
                "cx": float(cx),
                "cy": float(cy),
                "r": float(r),
                "a0": float(a_start),
                "a1": float(a_end),
                "span_deg": float(span_deg),
                "sweep": 1,
                "large": 1 if span_deg > 180.0 else 0,
                "sx": float(cx + r * math.cos(a_start)),
                "sy": float(cy + r * math.sin(a_start)),
                "ex": float(cx + r * math.cos(a_end)),
                "ey": float(cy + r * math.sin(a_end)),
                "npts": max(5, int(round(arc_len / 2.5))),
            }
            if _verify_arc_on_ink(cand, bw_dil) < 0.87:
                continue
            if _arc_already_exists(cand, cur_arcs):
                continue
            cur_arcs.append(cand)
            for h in run:
                rm_set.add(h[1])
            added += 1
        return added

    if confirmed_circles:
        rm_p2b: set[int] = set()
        # Step 2b-i: Sweep every confirmed circle for all remaining spans (across column/grid/text gaps!)
        for cx_c, cy_c, r_c in list(confirmed_circles):
            _sweep_circle_spans(cx_c, cy_c, r_c, rm_p2b)

        # Step 2b-ii: Discover concentric twin beam rails (cx, cy, r +/- w) for w in [3.5..13.0]px!
        twin_circles: list[tuple[float, float, float]] = []
        for cx_c, cy_c, r_c in confirmed_circles:
            if r_c < 42.0:
                continue
            # Gather candidate remaining chords in the concentric annulus [r-13.5, r-3.2] U [r+3.2, r+13.5]
            dr_samples: list[tuple[float, float]] = []  # (dr, L)
            for idx, (x1, y1, x2, y2) in enumerate(cur_lines):
                if idx in rm_p2b:
                    continue
                L = math.hypot(x2 - x1, y2 - y1)
                if not (8.0 <= L <= min(130.0, 0.72 * r_c)):
                    continue
                r1 = math.hypot(x1 - cx_c, y1 - cy_c)
                r2 = math.hypot(x2 - cx_c, y2 - cy_c)
                if abs(r1 - r2) > 2.0:
                    continue
                rm_e = 0.5 * (r1 + r2)
                dr = rm_e - r_c
                if not (3.2 <= abs(dr) <= 13.5):
                    continue
                mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                ang_m = math.atan2(my - cy_c, mx - cx_c)
                tx, ty = -math.sin(ang_m), math.cos(ang_m)
                ux, uy = (x2 - x1) / L, (y2 - y1) / L
                if abs(ux * tx + uy * ty) < math.cos(math.radians(7.5)):
                    continue
                # Verify midpoint follows expected sagitta for r_cand = rm_e
                sag_e = rm_e - math.sqrt(max(0.0, rm_e * rm_e - 0.25 * L * L))
                if abs(math.hypot(mx - cx_c, my - cy_c) - (rm_e - sag_e)) > 1.4:
                    continue
                dr_samples.append((dr, L))
            if not dr_samples:
                continue
            # Check positive (+w) and negative (-w) concentric twin rails separately
            for sgn_side in (-1.0, 1.0):
                side_s = [(dr, L) for dr, L in dr_samples if dr * sgn_side > 0.0]
                if len(side_s) < 2 or sum(x[1] for x in side_s) < 42.0:
                    continue
                # Find sharpest 1.6px-wide dr peak weighted by chord length
                best_pk = None
                for dr0, _L0 in side_s:
                    in_pk = [(dr, L) for dr, L in side_s if abs(dr - dr0) <= 1.1]
                    tot_L = sum(x[1] for x in in_pk)
                    if len(in_pk) >= 2 and tot_L >= 42.0:
                        if best_pk is None or tot_L > best_pk[0]:
                            best_pk = (tot_L, in_pk)
                if best_pk is None:
                    continue
                med_dr = float(np.median([x[0] for x in best_pk[1]]))
                r_twin = r_c + med_dr
                if 32.0 <= r_twin <= 650.0:
                    if not any(math.hypot(cx_c - u[0], cy_c - u[1]) <= 8.0 and abs(r_twin - u[2]) <= 2.4 for u in confirmed_circles + twin_circles):
                        twin_circles.append((cx_c, cy_c, r_twin))

        for cx_t, cy_t, r_t in twin_circles:
            _sweep_circle_spans(cx_t, cy_t, r_t, rm_p2b)

        if rm_p2b:
            cur_lines = [l for i, l in enumerate(cur_lines) if i not in rm_p2b]

    return cur_lines, cur_arcs


def extract_primitives_v4(
    gray: np.ndarray,
    tmask: np.ndarray | None = None,
    enable_micro_arc: bool = True,
) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]], list[tuple[float, float, float]]]:
    """Extract CAD geometric primitives (lines, arcs, circles) from a grayscale drawing and OCR text mask.

    Returns:
        lines:   list of (x1, y1, x2, y2)
        arcs:    list of dicts with keys {cx, cy, r, a0, a1, span_deg, large, sweep, sx, sy, ex, ey}
        circles: list of (cx, cy, r)
    """
    H, W = gray.shape[:2]
    tmask_b = np.zeros((H, W), dtype=bool) if tmask is None else (tmask > 0)

    bw_ridge = dark_ridge_mask(gray)
    bw_geo = bw_ridge & (~tmask_b)
    ink_geo = ((gray < 180) & (~tmask_b)).astype(np.uint8)
    bw_dil = cv2.dilate(ink_geo, np.ones((3, 3), np.uint8)) > 0
    bw_dil2 = cv2.dilate(ink_geo, np.ones((5, 5), np.uint8)) > 0
    valid_mask = bw_dil | tmask_b
    corridor_tilted = bw_dil2 | tmask_b

    # Stage 2: High-precision filled dot-tick circles (e.g. DIMBLK=DOT)
    dot_circles = _detect_dot_tick_circles_v4(gray)

    # Stage 3: Skeletonization + junction-aware tangent tracing + nearby-junction opposite-stub fusion
    ske = skeletonize(bw_geo)
    g = sknw.build_sknw(ske, multi=True, iso=False, ring=True, full=False)
    chains, fused_ticks = _trace_chains_v4(g, bw_dil)

    # Stage 4: Chain classification (LSQ lines, shallow+tight MDL arcs, closed circles)
    raw_lines: list[tuple[float, float, float, float]] = []
    raw_arcs: list[dict[str, Any]] = []
    raw_circles: list[tuple[float, float, float]] = []
    for pts, closed in chains:
        ls, acs, crs = _classify_chain_v4(pts, bw_dil, closed=closed)
        raw_lines.extend(ls)
        raw_arcs.extend(acs)
        raw_circles.extend(crs)

    stitched_arcs, stitched_circles = _stitch_arcs_and_circles_v4(
        raw_arcs, raw_circles, bw_dil, extra_circles=dot_circles
    )

    # Stage 5: Exact-TLS collinear merging -> white-gap splitting -> long-line stitching -> dot-circle splitting
    merged_lines = _merge_collinear_v4(raw_lines, bw_dil, valid_mask)
    raw_valid_tilted = (ink_geo > 0) | tmask_b
    white_split_lines = _split_lines_on_white_v4(
        merged_lines, valid_mask, corridor_tilted, max_white_run=3, raw_valid=raw_valid_tilted
    )
    stitched_lines = _stitch_long_lines_v4(white_split_lines, bw_dil, bw_dil2, tmask_b, raw_ink=ink_geo)
    split_lines = _split_lines_at_dot_circles(stitched_lines, dot_circles)

    # Stage 6: Band-subtracted 4-quadrant perpendicular-crossing 45/135-deg tick recovery
    crossing_ticks = _detect_crossing_diag_ticks_v4(gray, tmask_b, split_lines)

    # Stage 7: Dual-thickness L0 pruning (protects verified crossing ticks from cov_thick!)
    final_lines, final_arcs, final_circles = _l0_prune_v4(
        split_lines, fused_ticks + crossing_ticks, stitched_arcs, stitched_circles, (H, W)
    )

    # Stage 7b: Recover fragmented circles & large-radius curved beams/balconies from polyline chords
    final_lines, final_circles = _recover_circles_from_polylines_v4(
        final_lines, final_circles, bw_dil, valid_mask
    )
    final_lines, final_arcs = _recover_large_arcs_v4(
        final_lines, final_arcs, bw_dil, valid_mask
    )

    # Stage 8: 2x upscaled local ROI micro-arc & fixture recovery
    if enable_micro_arc:
        try:
            from micro_arc import recover_micro_primitives_2x

            final_lines, final_arcs, final_circles = recover_micro_primitives_2x(
                gray, tmask_b, final_lines, final_arcs, final_circles
            )
        except ImportError:
            pass

    clean_arcs = [
        {
            "cx": float(a["cx"]),
            "cy": float(a["cy"]),
            "r": float(a["r"]),
            "a0": float(a["a0"]),
            "a1": float(a["a1"]),
            "span_deg": float(a["span_deg"]),
            "large": int(a["large"]),
            "sweep": int(a["sweep"]),
            "sx": float(a["sx"]),
            "sy": float(a["sy"]),
            "ex": float(a["ex"]),
            "ey": float(a["ey"]),
        }
        for a in final_arcs
    ]
    return final_lines, clean_arcs, final_circles
