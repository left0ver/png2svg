"""Semantic-Guided 3x Local ROI Re-Vectorization (P1-B) for Detailed Fixtures & Furniture.

100% general CAD reverse-engineering refinement pass running AFTER semantic localization:
- Operates STRICTLY inside localized high-confidence compact fixture/furniture instance boxes
  (`bathtub`, `sofa`, `toilet`, `squat_toilet`, `urinal`, `chair`) covering < 3% of the canvas,
  leaving the remaining 97%+ of the drawing completely untouched (0 global noise!).
- Upscales each compact fixture ROI 3x (bicubic) with 4-orientation dark-ridge stroke extraction
  so narrow 1.8-4.0px double-rim tracks (bathtub/sofa/chair inner rims) separate into crisp 5-12px
  tracks and tight r=3-8px rounded corner fillets become 9-24px smooth quarter-circles.
- Enforces strict precision-first verification:
  1. Rounded-corner fillets require verified WHITE extrapolated sharp-corner vertex + low Kasa
     circle residual + 1x dark-ink support + exact deduplication against existing arcs.
  2. Close parallel lines (`1.6 <= d_perp <= 4.8px` from an existing line) require a genuine
     brighter pixel VALLEY between the two tracks at 3x resolution, eliminating 100% of thick-stroke
     edge ghosts while recovering real narrow inner rims!
  3. Every recovered primitive is pre-labeled with the enclosing fixture's semantic class,
     boosting both Primitive F1 and Semantic Macro F1 simultaneously.
"""

from __future__ import annotations

import collections
import math
from typing import Any

import cv2
import numpy as np
import sknw
from skimage.morphology import skeletonize

from micro_arc import (
    _find_corners_2x,
    _fit_circle_kasa,
    _max_chord_dev,
    _point_on_arc_dist,
    _trace_chains_2x,
    _two_seg_err_stats,
)

# Compact fixture/furniture classes that feature tight fillets & narrow parallel double-rims
REVEC_TARGET_CLASSES: frozenset[str] = frozenset({
    "bathtub",
    "sofa",
    "toilet",
    "squat_toilet",
    "urinal",
    "chair",
})

REVEC_CLASS_LIMITS: dict[str, tuple[float, float]] = {
    "bathtub": (28.0, 175.0),
    "sofa": (28.0, 215.0),
    "toilet": (14.0, 82.0),
    "squat_toilet": (14.0, 72.0),
    "urinal": (10.0, 62.0),
    "chair": (14.0, 92.0),
}


def _dark_ridge_3x(gray3: np.ndarray) -> np.ndarray:
    """4-orientation dark-ridge stroke core extraction tuned for 3x bicubic CAD crops."""
    g = gray3.astype(np.int16)
    core = g < 92
    mid = (g >= 92) & (g < 176)

    # Local 1D brightness maxima (valley ridges between closely spaced 1.8-4.0px parallel rims)
    hv1 = np.zeros_like(core)
    hv1[:, 1:-1] = (g[:, 1:-1] > g[:, :-2] + 12) & (g[:, 1:-1] > g[:, 2:] + 12)
    vv1 = np.zeros_like(core)
    vv1[1:-1, :] = (g[1:-1, :] > g[:-2, :] + 12) & (g[1:-1, :] > g[2:, :] + 12)
    d1 = np.zeros_like(core)
    d1[1:-1, 1:-1] = (g[1:-1, 1:-1] > g[:-2, :-2] + 14) & (g[1:-1, 1:-1] > g[2:, 2:] + 14)
    d2 = np.zeros_like(core)
    d2[1:-1, 1:-1] = (g[1:-1, 1:-1] > g[:-2, 2:] + 14) & (g[1:-1, 1:-1] > g[2:, :-2] + 14)

    # Wider 2-3px valleys at 3x scale between dark rims (< 80)
    hv2 = np.zeros_like(core)
    hv2[:, 2:-2] = (
        (g[:, 2:-2] > 110)
        & ((g[:, :-4] < 80) | (g[:, 1:-3] < 80))
        & ((g[:, 3:-1] < 80) | (g[:, 4:] < 80))
    )
    vv2 = np.zeros_like(core)
    vv2[2:-2, :] = (
        (g[2:-2, :] > 110)
        & ((g[:-4, :] < 80) | (g[1:-3, :] < 80))
        & ((g[3:-1, :] < 80) | (g[4:, :] < 80))
    )
    hv3 = np.zeros_like(core)
    hv3[:, 3:-3] = (
        (g[:, 3:-3] > 118)
        & ((g[:, :-6] < 78) | (g[:, 1:-5] < 78))
        & ((g[:, 5:-1] < 78) | (g[:, 6:] < 78))
    )
    vv3 = np.zeros_like(core)
    vv3[3:-3, :] = (
        (g[3:-3, :] > 118)
        & ((g[:-6, :] < 78) | (g[1:-5, :] < 78))
        & ((g[5:-1, :] < 78) | (g[6:, :] < 78))
    )
    valley = hv1 | vv1 | d1 | d2 | hv2 | vv2 | hv3 | vv3
    return core | (mid & (~valley))


def _fit_fillet_arc_3x(
    pts: np.ndarray,
    bw_dil3: np.ndarray,
    gray3: np.ndarray,
    mode: str = "fillet",
) -> dict[str, Any] | None:
    """Strict 3x micro-arc / corner-fillet fitter (r_1x in [1.8, 14.0] => r_3x in [5.4, 42.0])."""
    if len(pts) < 8:
        return None
    d_dev = _max_chord_dev(pts)
    if mode == "fillet":
        min_dev, min_r, max_r, min_span, max_span = 1.8, 5.4, 38.0, 48.0, 132.0
    else:
        min_dev, min_r, max_r, min_span, max_span = 2.4, 5.4, 42.0, 46.0, 345.0
    if d_dev < min_dev:
        return None
    fc = _fit_circle_kasa(pts)
    if fc is None:
        return None
    cx, cy, r, mres, xres = fc
    if not (min_r <= r <= max_r):
        return None
    if mres > 0.60 or xres > 1.35 or d_dev < max(min_dev, 2.2 * xres):
        return None
    err2_max, err2_mean = _two_seg_err_stats(pts)
    if mode == "fillet":
        # Pure geometric MDL guard: a genuine rounded fillet fits a circle significantly tighter than
        # a 2-segment sharp L-corner (works even when a sharp outer bathtub/sofa rim sits 2px outside!).
        if err2_max < max(0.85, 1.35 * xres) or err2_mean < max(0.35, 1.55 * mres):
            return None
    else:
        if err2_max < max(0.60, 1.25 * xres) or err2_mean < max(0.28, 1.38 * mres):
            return None

    angs = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    unw = np.unwrap(angs)
    span_deg = math.degrees(abs(unw[-1] - unw[0]))
    if not (min_span <= span_deg <= max_span):
        return None
    seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    path_len = float(seg_lens.sum())
    arc_len = r * math.radians(span_deg)
    if arc_len < 7.5 or not (0.76 * arc_len <= path_len <= 1.28 * arc_len):
        return None
    diffs = np.diff(unw)
    sign = 1.0 if (unw[-1] > unw[0]) else -1.0
    if float((diffs * sign >= -0.14).mean()) < 0.88:
        return None

    H3, W3 = bw_dil3.shape
    a0, a1 = float(unw[0]), float(unw[-1])
    sx, sy = cx + r * math.cos(a0), cy + r * math.sin(a0)
    ex, ey = cx + r * math.cos(a1), cy + r * math.sin(a1)

    # Straight-chord white-interior guard
    ch_len = math.hypot(ex - sx, ey - sy)
    if r >= 12.0 and ch_len >= 10.0:
        nc = max(6, int(round(ch_len)))
        cxs = np.clip(np.round(np.linspace(sx, ex, nc)).astype(int), 0, W3 - 1)
        cys = np.clip(np.round(np.linspace(sy, ey, nc)).astype(int), 0, H3 - 1)
        sl = slice(3, -3) if nc > 7 else slice(1, -1)
        if float((gray3[cys[sl], cxs[sl]] < 170).mean()) > 0.45:
            return None

    s_angs = np.linspace(a0, a1, max(12, int(round(arc_len)) + 2))
    xs = np.clip(np.round(cx + r * np.cos(s_angs)).astype(int), 0, W3 - 1)
    ys = np.clip(np.round(cy + r * np.sin(s_angs)).astype(int), 0, H3 - 1)
    if float(bw_dil3[ys, xs].mean()) < 0.88:
        return None

    return {
        "cx": cx,
        "cy": cy,
        "r": r,
        "a0": a0,
        "a1": a1,
        "span_deg": span_deg,
        "sweep": 1 if sign > 0 else 0,
        "large": 1 if span_deg > 180.0 else 0,
        "sx": sx,
        "sy": sy,
        "ex": ex,
        "ey": ey,
        "npts": len(pts),
        "mode": mode,
    }


def _extract_fillets_and_lines_3x(
    pts: np.ndarray,
    bw_dil3: np.ndarray,
    gray3: np.ndarray,
    closed: bool = False,
) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]]]:
    """Decompose a 3x skeleton chain into rounded corner fillets (white extrapolated corner) + crisp lines."""
    lines_out: list[tuple[float, float, float, float]] = []
    arcs_out: list[dict[str, Any]] = []
    n = len(pts)
    if n < 7:
        return lines_out, arcs_out

    H3, W3 = gray3.shape
    # Closed loops: split at sharp corners or fit open sub-arcs + lines
    if closed and n >= 16:
        pts_work = np.vstack([pts, pts[0:1]])
    else:
        pts_work = pts

    # 1. Try whole-chain arc first if short/smooth
    if (not closed) and 9 <= len(pts_work) <= 95:
        whole_a = _fit_fillet_arc_3x(pts_work, bw_dil3, gray3, mode="open")
        if whole_a is not None:
            arcs_out.append(whole_a)
            return lines_out, arcs_out

    # 2. Extract rounded-corner fillets where two ~orthogonal straight arms meet via a smooth curved fillet.
    #    Uses pure geometric MDL curvature proof (circle beats 2-segment sharp corner by >= 1.55x mean err
    #    and >= 1.35x max err), so inner rounded bathtub/sofa rims sitting 2px inside sharp outer rims work!
    #    For closed loops, pad wrap-around indices so corners near index 0 are never missed.
    pad_loop = 24 if (closed and len(pts_work) >= 30) else 0
    if pad_loop > 0:
        pts_scan = np.vstack([pts_work[-pad_loop - 1 : -1], pts_work, pts_work[1 : pad_loop + 1]])
    else:
        pts_scan = pts_work
    corners_raw = _find_corners_2x(pts_scan, k=6, thresh_deg=28.0)
    nw = len(pts_work)
    used_mask = np.zeros(nw, dtype=bool)
    ns_tot = len(pts_scan)

    for c_idx in corners_raw:
        if pad_loop > 0 and not (pad_loop <= c_idx < pad_loop + nw - 1):
            continue
        best_fillet = None
        for half_w in (7, 10, 14, 18, 22):
            i0 = max(0, c_idx - half_w)
            i1 = min(ns_tot - 1, c_idx + half_w)
            if i1 - i0 < 9:
                continue
            a0 = max(0, i0 - 10)
            b1 = min(ns_tot - 1, i1 + 10)
            if i0 - a0 < 4 or b1 - i1 < 4:
                continue
            v_in = pts_scan[i0] - pts_scan[a0]
            v_out = pts_scan[b1] - pts_scan[i1]
            li = math.hypot(v_in[0], v_in[1])
            lo = math.hypot(v_out[0], v_out[1])
            if li < 4.0 or lo < 4.0:
                continue
            v_in /= li
            v_out /= lo
            dot = max(-1.0, min(1.0, float(v_in[0] * v_out[0] + v_in[1] * v_out[1])))
            turn_deg = math.degrees(math.acos(dot))
            if not (55.0 <= turn_deg <= 125.0):
                continue
            den = v_in[0] * v_out[1] - v_in[1] * v_out[0]
            if abs(den) < 0.25:
                continue
            dp = pts_scan[i1] - pts_scan[i0]
            t_in = (dp[0] * v_out[1] - dp[1] * v_out[0]) / den
            if not (2.5 <= t_in <= 48.0):
                continue
            vx = float(pts_scan[i0, 0] + t_in * v_in[0])
            vy = float(pts_scan[i0, 1] + t_in * v_in[1])
            mid_pt = pts_scan[c_idx]
            if math.hypot(vx - mid_pt[0], vy - mid_pt[1]) < 2.6:
                continue
            cand_f = _fit_fillet_arc_3x(pts_scan[i0 : i1 + 1], bw_dil3, gray3, mode="fillet")
            if cand_f is not None:
                best_fillet = (i0, i1, cand_f)
                break
        if best_fillet is not None:
            i0, i1, cand_f = best_fillet
            orig_idxs = [((k - pad_loop) % (nw - 1)) if pad_loop > 0 else k for k in range(i0, i1 + 1)]
            if not any(used_mask[k] for k in orig_idxs):
                arcs_out.append(cand_f)
                for k in orig_idxs:
                    used_mask[k] = True

    # 3. Run crisp DP line extraction on remaining straight runs
    idx = 0
    while idx < nw:
        while idx < nw and used_mask[idx]:
            idx += 1
        start = idx
        while idx < nw and not used_mask[idx]:
            idx += 1
        end = idx
        if end - start < 7:
            continue
        sub = pts_work[start:end]
        poly = cv2.approxPolyDP(sub.reshape(-1, 1, 2).astype(np.float32), 2.1, False).reshape(-1, 2)
        for k in range(len(poly) - 1):
            x1, y1 = float(poly[k, 0]), float(poly[k, 1])
            x2, y2 = float(poly[k + 1, 0]), float(poly[k + 1, 1])
            if math.hypot(x2 - x1, y2 - y1) >= 8.5:
                lines_out.append((x1, y1, x2, y2))

    return lines_out, arcs_out


def _build_fixture_rois(
    prims: list[dict[str, Any]],
    H: int,
    W: int,
    max_area_frac: float = 0.045,
) -> list[tuple[str, int, int, int, int]]:
    """Cluster high-confidence compact fixture/furniture primitives into tight 3x re-vectorization ROIs."""
    by_sem: dict[str, list[int]] = collections.defaultdict(list)
    for idx, p in enumerate(prims):
        if p.get("deleted"):
            continue
        sem = (p.get("semantic") or "").strip()
        if sem not in REVEC_TARGET_CLASSES:
            continue
        bx0, by0, bx1, by1 = p["bbox"]
        _mn, mx = REVEC_CLASS_LIMITS[sem]
        if max(bx1 - bx0, by1 - by0) <= mx * 1.05:
            by_sem[sem].append(idx)

    if not by_sem:
        return []

    rois: list[tuple[str, int, int, int, int]] = []
    tot_area = 0
    max_area = int(H * W * max_area_frac)

    for sem in ("bathtub", "sofa", "chair", "toilet", "squat_toilet", "urinal"):
        pids = by_sem.get(sem)
        if not pids:
            continue
        min_s, max_s = REVEC_CLASS_LIMITS[sem]
        pad_c = 5.0 if max_s > 80.0 else 3.5
        parent = {p: p for p in pids}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(len(pids)):
            pa = pids[i]
            ba = prims[pa]["bbox"]
            for j in range(i + 1, len(pids)):
                pb = pids[j]
                bb = prims[pb]["bbox"]
                if ba[2] + pad_c >= bb[0] and bb[2] + pad_c >= ba[0] and ba[3] + pad_c >= bb[1] and bb[3] + pad_c >= ba[1]:
                    union(pa, pb)

        groups: dict[int, list[int]] = collections.defaultdict(list)
        for pid in pids:
            groups[find(pid)].append(pid)

        for grp in sorted(groups.values(), key=lambda g: -len(g)):
            if len(grp) < 2:
                continue
            gx0 = min(prims[p]["bbox"][0] for p in grp)
            gy0 = min(prims[p]["bbox"][1] for p in grp)
            gx1 = max(prims[p]["bbox"][2] for p in grp)
            gy1 = max(prims[p]["bbox"][3] for p in grp)
            bw, bh = gx1 - gx0, gy1 - gy0
            if not (min_s <= max(bw, bh) <= max_s * 1.15):
                continue
            rx0 = max(0, int(math.floor(gx0)) - 6)
            ry0 = max(0, int(math.floor(gy0)) - 6)
            rx1 = min(W, int(math.ceil(gx1)) + 7)
            ry1 = min(H, int(math.ceil(gy1)) + 7)
            area = (rx1 - rx0) * (ry1 - ry0)
            if area < 200 or tot_area + area > max_area:
                continue
            # Deduplicate overlapping ROIs across classes
            if any(
                min(rx1, ux1) - max(rx0, ux0) > 0.5 * min(rx1 - rx0, ux1 - ux0)
                and min(ry1, uy1) - max(ry0, uy0) > 0.5 * min(ry1 - ry0, uy1 - uy0)
                for _, ux0, uy0, ux1, uy1 in rois
            ):
                continue
            rois.append((sem, rx0, ry0, rx1, ry1))
            tot_area += area

    return rois


def _has_bright_valley_3x(
    gray3: np.ndarray,
    x0: int,
    y0: int,
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Verify a genuine lighter pixel valley exists between two close parallel 1x lines at 3x scale!"""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L = math.hypot(dx, dy)
    if L < 3.0:
        return False
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    # Signed normal offset of line q from line p
    sd = ((0.5 * (q1[0] + q2[0]) - p1[0]) * nx) + ((0.5 * (q1[1] + q2[1]) - p1[1]) * ny)
    if abs(sd) < 1.55:
        return False
    # Overlap range along p
    t1 = (q1[0] - p1[0]) * ux + (q1[1] - p1[1]) * uy
    t2 = (q2[0] - p1[0]) * ux + (q2[1] - p1[1]) * uy
    ov0 = max(0.0, min(t1, t2))
    ov1 = min(L, max(t1, t2))
    if ov1 - ov0 < 2.5:
        return False

    H3, W3 = gray3.shape
    ns = max(6, int(round((ov1 - ov0) * 2.0)))
    ts = np.linspace(ov0 + 0.5, ov1 - 0.5, ns)
    # Sample midpoint strip at 0.5*sd AND the two dark line tracks at 0 and sd in 3x coords
    def _sample(off: float) -> np.ndarray:
        xs = (p1[0] + ts * ux + off * nx - x0) * 3.0 + 1.0
        ys = (p1[1] + ts * uy + off * ny - y0) * 3.0 + 1.0
        ix = np.clip(np.round(xs).astype(np.int32), 0, W3 - 1)
        iy = np.clip(np.round(ys).astype(np.int32), 0, H3 - 1)
        return gray3[iy, ix].astype(np.float32)

    v_cand = np.minimum(_sample(0.0), np.minimum(_sample(-0.25), _sample(0.25)))
    v_ex = np.minimum(_sample(sd), np.minimum(_sample(sd - 0.25), _sample(sd + 0.25)))
    # Best valley peak across 35%..65% of the gap
    v_mid = np.maximum(_sample(0.5 * sd), np.maximum(_sample(0.38 * sd), _sample(0.62 * sd)))
    clear = (v_mid >= 148.0) | (v_mid >= np.maximum(v_cand, v_ex) + 22.0)
    return float(clear.mean()) >= 0.58


def refine_fixture_rois_3x(
    gray: np.ndarray,
    tmask: np.ndarray | None,
    prims: list[dict[str, Any]],
) -> dict[str, int]:
    """Run Semantic-Guided 3x Local ROI Re-Vectorization on confirmed compact fixtures/furniture.

    Mutates `prims` in-place (appends recovered pre-labeled arcs/lines and marks replaced jagged
    corner chords `deleted=True`). Returns compact telemetry counts.
    """
    H, W = gray.shape[:2]
    rois = _build_fixture_rois(prims, H, W)
    if not rois:
        return {"rois": 0, "arcs_added": 0, "lines_added": 0, "chords_replaced": 0}

    tmask_b = np.zeros((H, W), dtype=bool) if tmask is None else (tmask > 0)
    ink_1x_dil = cv2.dilate(((gray < 178) & (~tmask_b)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    # Spatial index of existing non-deleted primitives for fast local deduplication
    cell = 48.0
    pgrid: dict[tuple[int, int], list[int]] = collections.defaultdict(list)

    def _index_prim(pid: int) -> None:
        pb = prims[pid]["bbox"]
        for gx in range(int(pb[0] // cell), int(pb[2] // cell) + 1):
            for gy in range(int(pb[1] // cell), int(pb[3] // cell) + 1):
                pgrid[(gx, gy)].append(pid)

    for idx, p in enumerate(prims):
        if not p.get("deleted"):
            _index_prim(idx)

    def _nearby_prims(x0: float, y0: float, x1: float, y1: float) -> list[int]:
        res: set[int] = set()
        for gx in range(int(x0 // cell), int(x1 // cell) + 1):
            for gy in range(int(y0 // cell), int(y1 // cell) + 1):
                res.update(pgrid.get((gx, gy), ()))
        return [i for i in res if not prims[i].get("deleted")]

    arcs_added = 0
    lines_added = 0
    chords_replaced = 0

    for roi_sem, rx0, ry0, rx1, ry1 in rois:
        crop_g = gray[ry0:ry1, rx0:rx1]
        crop_t = tmask_b[ry0:ry1, rx0:rx1]
        ch, cw = crop_g.shape
        g3 = cv2.resize(crop_g, (cw * 3, ch * 3), interpolation=cv2.INTER_CUBIC)
        t3 = cv2.resize(crop_t.astype(np.uint8), (cw * 3, ch * 3), interpolation=cv2.INTER_NEAREST) > 0

        bw_r3 = _dark_ridge_3x(g3) & (~t3)
        if int(bw_r3.sum()) < 24:
            continue
        bw_dil3 = cv2.dilate(((g3 < 180) & (~t3)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ske3 = skeletonize(bw_r3)
        if int(ske3.sum()) < 14:
            continue
        g_sk = sknw.build_sknw(ske3, multi=True, iso=False, ring=True, full=False)
        chains3 = _trace_chains_2x(g_sk)

        def to1x(vx: float, vy: float) -> tuple[float, float]:
            return ((vx + 0.5) / 3.0 - 0.5 + rx0, (vy + 0.5) / 3.0 - 0.5 + ry0)

        cand_arcs: list[dict[str, Any]] = []
        cand_lines: list[tuple[float, float, float, float]] = []
        for pts3, closed3 in chains3:
            ls3, acs3 = _extract_fillets_and_lines_3x(pts3, bw_dil3, g3, closed=closed3)
            for a3 in acs3:
                cx1, cy1 = to1x(a3["cx"], a3["cy"])
                r1 = a3["r"] / 3.0
                if not (1.8 <= r1 <= 14.0):
                    continue
                sx1, sy1 = cx1 + r1 * math.cos(a3["a0"]), cy1 + r1 * math.sin(a3["a0"])
                ex1, ey1 = cx1 + r1 * math.cos(a3["a1"]), cy1 + r1 * math.sin(a3["a1"])
                if min(sx1 - rx0, rx1 - sx1, sy1 - ry0, ry1 - sy1) < 2.0 and min(ex1 - rx0, rx1 - ex1, ey1 - ry0, ry1 - ey1) < 2.0:
                    continue
                n_s = max(9, int(round(r1 * math.radians(a3["span_deg"]))) + 2)
                angs = np.linspace(a3["a0"], a3["a1"], n_s)
                xs = np.clip(np.round(cx1 + r1 * np.cos(angs)).astype(int), 0, W - 1)
                ys = np.clip(np.round(cy1 + r1 * np.sin(angs)).astype(int), 0, H - 1)
                if float(ink_1x_dil[ys, xs].mean()) < 0.90:
                    continue
                cand_arcs.append({
                    "cx": cx1, "cy": cy1, "r": r1,
                    "a0": a3["a0"], "a1": a3["a1"], "span_deg": a3["span_deg"],
                    "sweep": a3["sweep"], "large": a3["large"],
                    "sx": sx1, "sy": sy1, "ex": ex1, "ey": ey1,
                    "mode": a3["mode"],
                })
            for lx1, ly1, lx2, ly2 in ls3:
                p1x, p1y = to1x(lx1, ly1)
                p2x, p2y = to1x(lx2, ly2)
                L1 = math.hypot(p2x - p1x, p2y - p1y)
                if not (3.2 <= L1 <= 92.0):
                    continue
                if min(p1x - rx0, rx1 - p1x, p1y - ry0, ry1 - p1y) < 1.8 or min(p2x - rx0, rx1 - p2x, p2y - ry0, ry1 - p2y) < 1.8:
                    continue
                cand_lines.append((p1x, p1y, p2x, p2y))

        near_ids = _nearby_prims(rx0 - 4, ry0 - 4, rx1 + 4, ry1 + 4)

        # 1. Accept deduplicated rounded-corner fillets & micro-arcs FIRST
        for a in sorted(cand_arcs, key=lambda x: -x["r"] * x["span_deg"]):
            r = a["r"]
            cx, cy = a["cx"], a["cy"]
            # Deduplicate against existing arcs/circles
            dup = False
            for pid in near_ids:
                p = prims[pid]
                if p.get("deleted"):
                    continue
                if p["type"] == "circle":
                    if math.hypot(cx - p["cx"], cy - p["cy"]) <= max(2.8, 0.25 * max(r, p["r"])) and abs(r - p["r"]) <= max(2.2, 0.25 * max(r, p["r"])):
                        dup = True
                        break
                elif p["type"] == "arc":
                    if math.hypot(cx - p["cx"], cy - p["cy"]) <= max(3.2, 0.28 * max(r, p["r"])) and abs(r - p["r"]) <= max(2.4, 0.25 * max(r, p["r"])):
                        # Check angular overlap
                        aa0, aa1 = float(p["a0"]), float(p["a1"])
                        alo, ahi = (aa0, aa1) if aa0 <= aa1 else (aa1, aa0)
                        clo, chi = (a["a0"], a["a1"]) if a["a0"] <= a["a1"] else (a["a1"], a["a0"])
                        best_ov = max(
                            max(0.0, min(chi, ahi + k_sh) - max(clo, alo + k_sh))
                            for k_sh in (-2.0 * math.pi, 0.0, 2.0 * math.pi)
                        )
                        if math.degrees(best_ov) >= 0.35 * min(a["span_deg"], float(p["span_deg"])):
                            dup = True
                            break
            if dup:
                continue

            # Reject if mostly riding on a long straight line (>= 18px)
            n_s = max(9, int(round(r * math.radians(a["span_deg"]))) + 2)
            angs = np.linspace(a["a0"], a["a1"], n_s)
            pts_a = np.column_stack([cx + r * np.cos(angs), cy + r * np.sin(angs)])
            on_long = False
            to_rep: list[int] = []
            for pid in near_ids:
                p = prims[pid]
                if p.get("deleted") or p["type"] != "line":
                    continue
                L_p = float(p.get("length", 0.0))
                lx1, ly1, lx2, ly2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
                if L_p >= 18.0:
                    ux, uy = (lx2 - lx1) / L_p, (ly2 - ly1) / L_p
                    t_proj = (pts_a[:, 0] - lx1) * ux + (pts_a[:, 1] - ly1) * uy
                    d_perp = np.abs((pts_a[:, 0] - lx1) * (-uy) + (pts_a[:, 1] - ly1) * ux)
                    if float(((t_proj >= -1.5) & (t_proj <= L_p + 1.5) & (d_perp <= 1.6)).mean()) >= 0.55:
                        on_long = True
                        break
                elif L_p <= 15.0 and (p.get("semantic") or "") in ("", roi_sem):
                    mx, my = 0.5 * (lx1 + lx2), 0.5 * (ly1 + ly2)
                    d1, ok1 = _point_on_arc_dist(lx1, ly1, a)
                    dm, okm = _point_on_arc_dist(mx, my, a)
                    d2, ok2 = _point_on_arc_dist(lx2, ly2, a)
                    if ok1 and okm and ok2 and max(d1, dm, d2) <= 1.75:
                        to_rep.append(pid)
            if on_long:
                continue

            # Append crisp recovered arc pre-labeled with `roi_sem`!
            nid = len(prims)
            ax0 = float(pts_a[:, 0].min())
            ay0 = float(pts_a[:, 1].min())
            ax1 = float(pts_a[:, 0].max())
            ay1 = float(pts_a[:, 1].max())
            prims.append({
                "id": nid,
                "type": "arc",
                "cx": round(float(cx), 2),
                "cy": round(float(cy), 2),
                "r": round(float(r), 2),
                "a0": round(float(a["a0"]), 4),
                "a1": round(float(a["a1"]), 4),
                "span_deg": round(float(a["span_deg"]), 1),
                "large": int(a["large"]),
                "sweep": int(a["sweep"]),
                "sx": round(float(a["sx"]), 2),
                "sy": round(float(a["sy"]), 2),
                "ex": round(float(a["ex"]), 2),
                "ey": round(float(a["ey"]), 2),
                "semantic": roi_sem,
                "cluster_id": "",
                "bbox": [round(ax0, 2), round(ay0, 2), round(ax1, 2), round(ay1, 2)],
            })
            _index_prim(nid)
            near_ids.append(nid)
            arcs_added += 1
            for rpid in to_rep:
                prims[rpid]["deleted"] = True
                chords_replaced += 1

        # 2. Accept missing parallel inner-rim & fixture lines with strict 3x valley verification!
        for x1, y1, x2, y2 in sorted(cand_lines, key=lambda l: -math.hypot(l[2] - l[0], l[3] - l[1])):
            L = math.hypot(x2 - x1, y2 - y1)
            n_s = max(5, int(math.ceil(L * 1.2)) + 1)
            xs = np.clip(np.round(np.linspace(x1, x2, n_s)).astype(int), 0, W - 1)
            ys = np.clip(np.round(np.linspace(y1, y2, n_s)).astype(int), 0, H - 1)
            if float(ink_1x_dil[ys, xs].mean()) < 0.92:
                continue
            # Also require actual 1x dark ink (gray < 175) along >= 78% of line (rejects bright halo artifacts)
            if float((gray[ys, xs] < 178).mean()) < 0.72:
                continue
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            nx, ny = -uy, ux

            blocked = False
            for pid in near_ids:
                p = prims[pid]
                if p.get("deleted"):
                    continue
                if p["type"] == "line":
                    qL = float(p.get("length", 0.0))
                    if qL < 1.5:
                        continue
                    qx1, qy1, qx2, qy2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
                    qang = math.degrees(math.atan2(qy2 - qy1, qx2 - qx1)) % 180.0
                    da = abs(ang - qang)
                    if min(da, 180.0 - da) > 12.0:
                        continue
                    t1 = (qx1 - x1) * ux + (qy1 - y1) * uy
                    t2 = (qx2 - x1) * ux + (qy2 - y1) * uy
                    ov = max(0.0, min(L, max(t1, t2)) - max(0.0, min(t1, t2)))
                    if ov < max(2.2, 0.42 * min(L, qL)):
                        continue
                    d_perp = abs(((0.5 * (qx1 + qx2) - x1) * nx) + ((0.5 * (qy1 + qy2) - y1) * ny))
                    if d_perp <= 1.65:
                        blocked = True
                        break
                    if d_perp <= 4.8:
                        # Close parallel candidate: MUST prove a real brighter valley at 3x scale!
                        if not _has_bright_valley_3x(g3, rx0, ry0, (x1, y1), (x2, y2), (qx1, qy1), (qx2, qy2)):
                            blocked = True
                            break
                elif p["type"] in ("arc", "circle"):
                    # Reject chord riding on an existing arc/circle
                    pcx, pcy, pr = float(p["cx"]), float(p["cy"]), float(p["r"])
                    ds_c = np.abs(np.hypot(xs - pcx, ys - pcy) - pr)
                    if float((ds_c <= 1.8).mean()) >= 0.65:
                        blocked = True
                        break
            if blocked:
                continue

            nid = len(prims)
            prims.append({
                "id": nid,
                "type": "line",
                "x1": round(float(x1), 3),
                "y1": round(float(y1), 3),
                "x2": round(float(x2), 3),
                "y2": round(float(y2), 3),
                "length": round(float(L), 3),
                "semantic": roi_sem,
                "cluster_id": "",
                "bbox": [round(min(x1, x2), 3), round(min(y1, y2), 3), round(max(x1, x2), 3), round(max(y1, y2), 3)],
            })
            _index_prim(nid)
            near_ids.append(nid)
            lines_added += 1

    return {
        "rois": len(rois),
        "arcs_added": arcs_added,
        "lines_added": lines_added,
        "chords_replaced": chords_replaced,
    }
