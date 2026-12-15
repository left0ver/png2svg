"""2x Upscaled Local ROI Micro-Arc, Rounded-Corner Fillet, Smooth-Oval & Short-Fixture Recovery.

Designed as Stage 8 of `vectorize_v4.py`.
Pipeline (100% offline, fast <0.5s/drawing CPU, strictly general CAD geometry):
1. Filter out isolated small text-like connected components (max(w,h) <= 20px, disconnected from
   CAD geometry) so unmasked OCR glyphs NEVER trigger false-positive micro-arcs or circles.
2. Detect compact ROIs with unexplained residual ink OR dense clusters of short 1x primitives
   (sanitary fixtures: sinks, toilets, urinals, bathtubs, sofas, chairs).
3. Upscale ONLY those compact ROIs 2x (bicubic) + run 4-orientation diagonal-aware dark-ridge
   extraction so 1.5-2.5px concentric fixture rims separate into clean 3-5px distinct strokes.
4. Trace 2x skeleton chains, then run:
   - Rounded-corner fillet detection: distinguishes sharp 90-deg corners (dark extrapolated vertex)
     from rounded fixture fillets (white extrapolated vertex -> extracts r_1x=1.4..9px corner arcs
     for bathtubs, sofas, toilets, squat toilets with zero FP on sharp walls/columns!).
   - Recursive smooth-oval poly-arc fitting: decomposes non-circular elliptical bowls (sinks/toilets/
     urinals) into ink-verified circular arcs instead of jagged straight polylines.
   - Small 2x fixture ring recovery & genuinely unexplained residual short-line extraction.
5. Transform back to 1x sub-pixel coordinates, verify strictly against 1x ink, deduplicate against
   1x primitives, and replace jagged 1x short polyline chords with crisp 2x micro-arcs.
"""

from __future__ import annotations

import collections
import math
from typing import Any

import cv2
import numpy as np
import sknw
from skimage.morphology import skeletonize


def _dark_ridge_2x(gray2: np.ndarray) -> np.ndarray:
    """4-orientation dark-ridge stroke core extraction at 2x scale."""
    g = gray2.astype(np.int16)
    core = g < 90
    mid = (g >= 90) & (g < 175)

    hv = np.zeros_like(core)
    hv[:, 1:-1] = (g[:, 1:-1] > g[:, :-2] + 16) & (g[:, 1:-1] > g[:, 2:] + 16)
    vv = np.zeros_like(core)
    vv[1:-1, :] = (g[1:-1, :] > g[:-2, :] + 16) & (g[1:-1, :] > g[2:, :] + 16)
    d1 = np.zeros_like(core)
    d1[1:-1, 1:-1] = (g[1:-1, 1:-1] > g[:-2, :-2] + 18) & (g[1:-1, 1:-1] > g[2:, 2:] + 18)
    d2 = np.zeros_like(core)
    d2[1:-1, 1:-1] = (g[1:-1, 1:-1] > g[:-2, 2:] + 18) & (g[1:-1, 1:-1] > g[2:, :-2] + 18)

    hv2 = np.zeros_like(core)
    hv2[:, 2:-2] = (
        (g[:, 2:-2] > 115)
        & ((g[:, :-4] < 70) | (g[:, 1:-3] < 70))
        & ((g[:, 3:-1] < 70) | (g[:, 4:] < 70))
    )
    vv2 = np.zeros_like(core)
    vv2[2:-2, :] = (
        (g[2:-2, :] > 115)
        & ((g[:-4, :] < 70) | (g[1:-3] < 70))
        & ((g[3:-1, :] < 70) | (g[4:, :] < 70))
    )
    return core | (mid & (~(hv | vv | d1 | d2 | hv2 | vv2)))


def _fit_circle_kasa(pts: np.ndarray):
    # Trim 1 pulled sknw junction pixel on each end when chain is long enough
    core = pts[1:-1] if len(pts) >= 12 else pts
    x = core[:, 0]
    y = core[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x))])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    val = c + cx * cx + cy * cy
    if val <= 0 or not np.isfinite(val):
        return None
    r = math.sqrt(val)
    dists = np.abs(np.hypot(core[:, 0] - cx, core[:, 1] - cy) - r)
    return float(cx), float(cy), float(r), float(dists.mean()), float(dists.max())


def _max_chord_dev(pts: np.ndarray) -> float:
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    L = math.hypot(v[0], v[1])
    if L < 1e-6:
        return float(np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1]).max())
    cross = np.abs((pts[:, 0] - p0[0]) * v[1] - (pts[:, 1] - p0[1]) * v[0])
    return float(cross.max() / L)


def _two_seg_err_stats(pts: np.ndarray) -> tuple[float, float]:
    """Return (max_err, mean_err) of the optimal 2-segment polyline split at max chord deviation."""
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    L = math.hypot(v[0], v[1])
    if L < 1e-6:
        idx = int(np.argmax(np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])))
    else:
        cross = np.abs((pts[:, 0] - p0[0]) * v[1] - (pts[:, 1] - p0[1]) * v[0])
        idx = int(np.argmax(cross))
    if idx <= 1 or idx >= len(pts) - 2:
        d = _max_chord_dev(pts)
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


def _find_corners_2x(pts: np.ndarray, k: int = 5, thresh_deg: float = 38.0) -> list[int]:
    n = len(pts)
    if n < 2 * k + 3:
        return []
    v1 = pts[k : n - k] - pts[: n - 2 * k]
    v2 = pts[2 * k :] - pts[k : n - k]
    l1 = np.hypot(v1[:, 0], v1[:, 1])
    l2 = np.hypot(v2[:, 0], v2[:, 1])
    valid = (l1 >= 2.0) & (l2 >= 2.0)
    angles = np.zeros(n, dtype=float)
    if valid.any():
        cos_a = np.clip(
            (v1[valid, 0] * v2[valid, 0] + v1[valid, 1] * v2[valid, 1]) / (l1[valid] * l2[valid]),
            -1.0,
            1.0,
        )
        angles[np.flatnonzero(valid) + k] = np.degrees(np.arccos(cos_a))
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


def _try_fit_arc_2x(
    pts: np.ndarray,
    bw_dil2: np.ndarray,
    gray2: np.ndarray,
    mode: str = "open",
) -> dict[str, Any] | None:
    """Strict 2x micro-arc MDL fitter with straight-chord white-interior guard.

    mode:
      - 'open': general curved segment (r_2x in [2.6, 20.0], span >= 44 deg)
      - 'oval': sub-arc of a smooth non-circular oval/bowl (r_2x in [2.6, 36.0], span >= 20 deg)
      - 'fillet': rounded corner arc whose extrapolated sharp vertex is verified WHITE (r_2x in [2.6, 18.0], span 45..135 deg)
    """
    n = len(pts)
    if n < 6:
        return None
    d_dev = _max_chord_dev(pts)
    if mode == "oval":
        min_dev, max_r, min_span, max_span = 1.15, 36.0, 22.0, 220.0
    elif mode == "fillet":
        min_dev, max_r, min_span, max_span = 1.15, 18.0, 48.0, 135.0
    else:
        min_dev, max_r, min_span, max_span = 1.95, 18.0, 48.0, 350.0

    if d_dev < min_dev:
        return None
    fc = _fit_circle_kasa(pts)
    if fc is None:
        return None
    cx, cy, r, mres, xres = fc
    if not (2.6 <= r <= max_r):
        return None
    if mode == "fillet":
        if mres > 0.42 or xres > 0.85 or d_dev < max(min_dev, 2.2 * xres):
            return None
    elif mode == "oval":
        if mres > 0.46 or xres > 0.95 or d_dev < max(min_dev, 2.0 * xres):
            return None
    else:
        if mres > 0.46 or xres > 0.98 or d_dev < max(min_dev, 2.4 * xres):
            return None

    err2_max, err2_mean = _two_seg_err_stats(pts)
    if mode == "open":
        if err2_max < max(0.55, 1.25 * xres) or err2_mean < max(0.24, 1.40 * mres):
            return None
    elif mode == "fillet":
        if err2_max < max(0.38, 1.15 * xres) or err2_mean < max(0.16, 1.35 * mres):
            return None
    else:
        if err2_mean < 1.15 * mres and d_dev < 2.0:
            return None

    angs = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    unw = np.unwrap(angs)
    span_deg = math.degrees(abs(unw[-1] - unw[0]))
    if not (min_span <= span_deg <= max_span):
        return None
    seg_lens = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    path_len = float(seg_lens.sum())
    arc_len = r * math.radians(span_deg)
    min_alen = 5.0 if mode in ("fillet", "oval") else 6.5
    if arc_len < min_alen or not (0.76 * arc_len <= path_len <= 1.30 * arc_len):
        return None
    diffs = np.diff(unw)
    sign = 1.0 if (unw[-1] > unw[0]) else -1.0
    if float((diffs * sign >= -0.14).mean()) < 0.88:
        return None

    H2, W2 = bw_dil2.shape
    a0, a1 = float(unw[0]), float(unw[-1])
    sx, sy = cx + r * math.cos(a0), cy + r * math.sin(a0)
    ex, ey = cx + r * math.cos(a1), cy + r * math.sin(a1)

    # Straight-chord white-interior guard (for r_2x >= 10px so tight r_1x < 5px micro-arcs aren't blocked by their own stroke!)
    ch_len = math.hypot(ex - sx, ey - sy)
    if r >= 10.0 and ch_len >= 7.0:
        nc = max(5, int(round(ch_len)))
        cxs = np.clip(np.round(np.linspace(sx, ex, nc)).astype(int), 0, W2 - 1)
        cys = np.clip(np.round(np.linspace(sy, ey, nc)).astype(int), 0, H2 - 1)
        sl = slice(2, -2) if nc > 5 else slice(1, -1)
        inner_dark = float((gray2[cys[sl], cxs[sl]] < 170).mean())
        if inner_dark > 0.50:
            return None

    # Verify arc sits solidly on 2x ink
    s_angs = np.linspace(a0, a1, max(11, int(round(arc_len)) + 2))
    xs = np.clip(np.round(cx + r * np.cos(s_angs)).astype(int), 0, W2 - 1)
    ys = np.clip(np.round(cy + r * np.sin(s_angs)).astype(int), 0, H2 - 1)
    if float(bw_dil2[ys, xs].mean()) < 0.86:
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
        "npts": n,
        "mode": mode,
    }


def _try_extract_fillet_at_corner(
    pts: np.ndarray,
    c: int,
    bw_dil2: np.ndarray,
    gray2: np.ndarray,
    closed: bool,
) -> tuple[int, int, dict[str, Any]] | None:
    """Test whether corner `c` is a ROUNDED FILLET (extrapolated sharp vertex lies in WHITE space!)
    rather than a sharp 90-deg corner (extrapolated vertex lies on BLACK ink!).

    Returns (start_offset, end_offset, arc_dict) relative to `c` (so fillet spans [c-lo, c+hi]), or None.
    """
    n = len(pts)
    H2, W2 = gray2.shape

    def get_sub(i0: int, i1: int) -> np.ndarray | None:
        if closed:
            idxs = np.arange(i0, i1 + 1) % n
            return pts[idxs]
        if i0 < 0 or i1 >= n:
            return None
        return pts[i0 : i1 + 1]

    # Try fillet half-widths w from largest (bathtub r_2x~10 -> w=9) down to smallest (sofa/toilet r_2x~3.5 -> w=3)
    for w in (10, 8, 6, 4, 3):
        if not closed and (c - w - 3 < 0 or c + w + 3 >= n):
            continue
        if closed and 2 * w + 8 >= n:
            continue
        leg_in = get_sub(c - w - 5, c - w)
        leg_out = get_sub(c + w, c + w + 5)
        if leg_in is None or leg_out is None:
            continue
        # Both flanking legs must be fairly straight!
        if _max_chord_dev(leg_in) > 1.1 or _max_chord_dev(leg_out) > 1.1:
            continue
        v1 = leg_in[-1] - leg_in[0]
        v2 = leg_out[-1] - leg_out[0]
        l1, l2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
        if l1 < 3.0 or l2 < 3.0:
            continue
        u1, u2 = v1 / l1, v2 / l2
        # Corner turn angle between incoming & outgoing legs should be ~55..125 deg (typical 90-deg fillet!)
        cos_t = float(u1[0] * u2[0] + u1[1] * u2[1])
        if abs(cos_t) > 0.55:
            continue
        # Extrapolate sharp intersection vertex V_sharp = intersect(leg_in, leg_out)
        det = u1[0] * (-u2[1]) - u1[1] * (-u2[0])
        if abs(det) < 0.5:
            continue
        rx, ry = leg_out[0, 0] - leg_in[-1, 0], leg_out[0, 1] - leg_in[-1, 1]
        t1 = (rx * (-u2[1]) - ry * (-u2[0])) / det
        vx = leg_in[-1, 0] + t1 * u1[0]
        vy = leg_in[-1, 1] + t1 * u1[1]
        ivx, ivy = int(round(vx)), int(round(vy))
        if not (1 <= ivx < W2 - 1 and 1 <= ivy < H2 - 1):
            continue
        # CRITICAL SHARP-VS-ROUNDED DISCRIMINATOR:
        # On a sharp 90-deg corner, V_sharp is BLACK INK (<120); on a rounded fillet, V_sharp is WHITE (>205)!
        d_corner = math.hypot(vx - pts[c, 0], vy - pts[c, 1])
        if d_corner < 1.5 or d_corner > 10.0:
            continue
        if int(gray2[ivy - 1 : ivy + 2, ivx - 1 : ivx + 2].min()) < 195:
            continue
        sub = get_sub(c - w, c + w)
        if sub is None:
            continue
        arc = _try_fit_arc_2x(sub, bw_dil2, gray2, mode="fillet")
        if arc is not None:
            # Verify extrapolated corner distance matches circular fillet geometry: d_corner ~ r*(sqrt(2)-1) = 0.414*r!
            r_exp = arc["r"] * 0.414
            if 0.45 * r_exp <= d_corner <= 1.85 * r_exp + 1.2:
                return w, w, arc
    return None


def _fit_polyarc_2x(
    pts: np.ndarray, bw_dil2: np.ndarray, gray2: np.ndarray, depth: int = 0
) -> list[dict[str, Any]] | None:
    """Recursively decompose a smooth curved open oval/bowl segment into ink-verified circular ARCs."""
    n = len(pts)
    if n < 7:
        return None
    arc = _try_fit_arc_2x(pts, bw_dil2, gray2, mode="oval")
    if arc is not None:
        return [arc]
    if depth >= 3 or n < 14:
        return None
    if _max_chord_dev(pts) < 1.6:
        return None
    # Split at point of max deviation from Kasa circle fit (or midpoint)
    fc = _fit_circle_kasa(pts)
    if fc is not None:
        cx, cy, r, _mr, _xr = fc
        errs = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        # Keep split away from extreme ends
        lo, hi = max(5, n // 4), min(n - 5, (3 * n) // 4)
        split = lo + int(np.argmax(errs[lo:hi])) if hi > lo else n // 2
    else:
        split = n // 2
    left = _fit_polyarc_2x(pts[: split + 1], bw_dil2, gray2, depth + 1)
    right = _fit_polyarc_2x(pts[split:], bw_dil2, gray2, depth + 1)
    if left and right:
        return left + right
    return None


def _segment_smooth_oval_2x(
    pts: np.ndarray, bw_dil2: np.ndarray, gray2: np.ndarray
) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]]]:
    """Split a closed smooth oval/bowl at its 4 PCA axis extrema and recursively fit circular arcs."""
    n = len(pts)
    if n < 24:
        return [], []
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[0] <= 2.0 or eigvals[1] <= 2.0:
        return [], []
    aspect = math.sqrt(eigvals[1] / eigvals[0])
    if aspect < 1.04 or aspect > 3.2:
        return [], []
    u_maj = eigvecs[:, 1]
    u_min = eigvecs[:, 0]
    p_maj = centered @ u_maj
    p_min = centered @ u_min
    cuts = sorted({
        int(np.argmax(p_maj)),
        int(np.argmin(p_maj)),
        int(np.argmax(p_min)),
        int(np.argmin(p_min)),
    })
    if len(cuts) < 3:
        return [], []
    out_l: list[tuple[float, float, float, float]] = []
    out_a: list[dict[str, Any]] = []
    for k in range(len(cuts)):
        a = cuts[k]
        b = cuts[(k + 1) % len(cuts)]
        sub = pts[a : b + 1] if b > a else np.vstack([pts[a:], pts[: b + 1]])
        if len(sub) < 6:
            continue
        pa = _fit_polyarc_2x(sub, bw_dil2, gray2, depth=1)
        if pa:
            out_a.extend(pa)
        elif _max_chord_dev(sub) <= 1.35:
            out_l.append((float(sub[0, 0]), float(sub[0, 1]), float(sub[-1, 0]), float(sub[-1, 1])))
    if len(out_a) < 2:
        return [], []
    return out_l, out_a


def _trace_chains_2x(g):
    """Tangent-continuous tracing for 2x local ROI graphs, detecting touched closed oval loops too."""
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
            if math.hypot(pts[0, 0] - ps[0], pts[0, 1] - ps[1]) <= 5.0:
                pts = np.vstack([ps, pts])
            if math.hypot(pts[-1, 0] - pe[0], pts[-1, 1] - pe[1]) <= 5.0:
                pts = np.vstack([pts, pe])
        edges.append({"id": len(edges), "s": s, "e": e, "pts": pts, "closed": (s == e)})

    node_inc = collections.defaultdict(list)
    for ed in edges:
        if ed["closed"]:
            continue
        pts = ed["pts"]
        n = len(pts)
        k_s = min(n - 1, 8)
        vs = pts[k_s] - pts[0]
        ls = math.hypot(vs[0], vs[1])
        if ls > 1e-6:
            node_inc[ed["s"]].append((ed["id"], 0, vs / ls, n))
        k_e = max(0, n - 1 - 8)
        ve = pts[k_e] - pts[-1]
        le = math.hypot(ve[0], ve[1])
        if le > 1e-6:
            node_inc[ed["e"]].append((ed["id"], 1, ve / le, n))

    pair_next: dict[tuple[int, int], tuple[int, int]] = {}
    for _node, inc in node_inc.items():
        if len(inc) < 2:
            continue
        cands = []
        for i in range(len(inc)):
            e1, _end1, v1, _n1 = inc[i]
            for j in range(i + 1, len(inc)):
                e2, _end2, v2, _n2 = inc[j]
                if e1 == e2:
                    continue
                dot = float(v1[0] * v2[0] + v1[1] * v2[1])
                if dot <= -0.92:
                    cands.append((dot, i, j))
        cands.sort()
        used: set[int] = set()
        for _dot, i, j in cands:
            if i in used or j in used:
                continue
            used.add(i)
            used.add(j)
            pair_next[(inc[i][0], inc[i][1])] = (inc[j][0], inc[j][1])
            pair_next[(inc[j][0], inc[j][1])] = (inc[i][0], inc[i][1])

    visited = [False] * len(edges)
    chains = []
    for ed in edges:
        if ed["closed"]:
            visited[ed["id"]] = True
            chains.append((ed["pts"], True))

    for ed in edges:
        eid = ed["id"]
        if visited[eid]:
            continue
        for start_end in (0, 1):
            if (eid, start_end) not in pair_next:
                cur_e, enter_end = eid, start_end
                pts_list, used_eids = [], []
                while not visited[cur_e]:
                    visited[cur_e] = True
                    used_eids.append(cur_e)
                    p = edges[cur_e]["pts"]
                    seg = p if enter_end == 0 else p[::-1]
                    pts_list.append(seg if not pts_list else seg[1:])
                    nxt = pair_next.get((cur_e, 1 - enter_end))
                    if nxt is None:
                        break
                    cur_e, enter_end = nxt
                full_pts = np.vstack(pts_list)
                if len(used_eids) == 1:
                    e0 = edges[used_eids[0]]
                    s, e = e0["s"], e0["e"]
                    chord = math.hypot(full_pts[-1, 0] - full_pts[0, 0], full_pts[-1, 1] - full_pts[0, 1])
                    is_spur = (deg.get(s, 0) == 1 and deg.get(e, 0) >= 3) or (deg.get(e, 0) == 1 and deg.get(s, 0) >= 3)
                    if is_spur and chord < 7.0:
                        break
                    if deg.get(s, 0) >= 3 and deg.get(e, 0) >= 3 and chord < 5.0:
                        break
                is_loop = (
                    len(full_pts) >= 20
                    and math.hypot(full_pts[0, 0] - full_pts[-1, 0], full_pts[0, 1] - full_pts[-1, 1]) <= 7.0
                )
                chains.append((full_pts, is_loop))
                break

    for ed in edges:
        eid = ed["id"]
        if visited[eid]:
            continue
        cur_e, enter_end = eid, 0
        pts_list = []
        while not visited[cur_e]:
            visited[cur_e] = True
            p = edges[cur_e]["pts"]
            seg = p if enter_end == 0 else p[::-1]
            pts_list.append(seg if not pts_list else seg[1:])
            nxt = pair_next.get((cur_e, 1 - enter_end))
            if nxt is None:
                break
            cur_e, enter_end = nxt
        full_pts = np.vstack(pts_list)
        is_loop = (
            len(full_pts) >= 16
            and math.hypot(full_pts[0, 0] - full_pts[-1, 0], full_pts[0, 1] - full_pts[-1, 1]) <= 7.0
        )
        chains.append((full_pts, is_loop))
    return chains


def _classify_chain_2x(pts: np.ndarray, bw_dil2: np.ndarray, gray2: np.ndarray, closed: bool = False, depth: int = 0):
    lines_out: list[tuple[float, float, float, float]] = []
    arcs_out: list[dict[str, Any]] = []
    circles_out: list[tuple[float, float, float]] = []
    n = len(pts)
    if n < 3:
        return lines_out, arcs_out, circles_out

    if closed and n >= 10:
        fc = _fit_circle_kasa(pts)
        if fc is not None:
            cx, cy, r, mres, xres = fc
            if 2.6 <= r <= 14.0 and mres <= 0.58 and xres <= 1.35:
                angs = np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)) % 360.0
                bins = np.zeros(12, dtype=bool)
                bins[(angs // 30).astype(int) % 12] = True
                if bins.sum() >= 10:
                    circles_out.append((cx, cy, r))
                    return lines_out, arcs_out, circles_out

    chord = math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1])
    if not closed and chord >= 4.2 and _max_chord_dev(pts) <= 1.25:
        lines_out.append((float(pts[0, 0]), float(pts[0, 1]), float(pts[-1, 0]), float(pts[-1, 1])))
        return lines_out, arcs_out, circles_out

    if not closed:
        arc = _try_fit_arc_2x(pts, bw_dil2, gray2, mode="open")
        if arc is not None:
            arcs_out.append(arc)
            return lines_out, arcs_out, circles_out

    if depth < 2:
        corners = _find_corners_2x(pts, k=5, thresh_deg=38.0)
        if not corners and n >= 18:
            corners = _find_corners_2x(pts, k=7, thresh_deg=30.0)
        if not corners and n >= 11:
            corners = _find_corners_2x(pts, k=3, thresh_deg=48.0)

        if closed and len(corners) <= 1:
            ol, oa = _segment_smooth_oval_2x(pts, bw_dil2, gray2)
            if oa:
                lines_out.extend(ol)
                arcs_out.extend(oa)
                return lines_out, arcs_out, circles_out

        if corners:
            # Test each corner for ROUNDED FILLET (extrapolated sharp vertex in WHITE space!) before sharp split!
            fillet_spans: list[tuple[int, int, dict[str, Any]]] = []
            sharp_cuts: list[int] = []
            for c in corners:
                fil = _try_extract_fillet_at_corner(pts, c, bw_dil2, gray2, closed=closed)
                if fil is not None:
                    w_lo, w_hi, farc = fil
                    fillet_spans.append((c - w_lo, c + w_hi, farc))
                else:
                    sharp_cuts.append(c)

            if fillet_spans and not closed:
                # Emit extracted fillet arcs and classify remaining non-fillet segments!
                events: list[tuple[int, int, dict[str, Any] | None]] = []
                for f0, f1, farc in sorted(fillet_spans):
                    events.append((max(0, f0), min(n - 1, f1), farc))
                for sc in sharp_cuts:
                    if not any(f0 <= sc <= f1 for f0, f1, _ in events):
                        events.append((sc, sc, None))
                events.sort()
                cur = 0
                for e0, e1, farc in events:
                    if e0 > cur + 2:
                        ls, acs, crs = _classify_chain_2x(pts[cur : e0 + 1], bw_dil2, gray2, closed=False, depth=depth + 1)
                        lines_out.extend(ls)
                        arcs_out.extend(acs)
                        circles_out.extend(crs)
                    if farc is not None:
                        arcs_out.append(farc)
                        cur = max(cur, e1)
                    else:
                        cur = max(cur, e0)
                if n - 1 > cur + 2:
                    ls, acs, crs = _classify_chain_2x(pts[cur:], bw_dil2, gray2, closed=False, depth=depth + 1)
                    lines_out.extend(ls)
                    arcs_out.extend(acs)
                    circles_out.extend(crs)
                return lines_out, arcs_out, circles_out

            if closed:
                if fillet_spans:
                    for _f0, _f1, farc in fillet_spans:
                        arcs_out.append(farc)
                for idx_c in range(len(corners)):
                    a = corners[idx_c]
                    b = corners[(idx_c + 1) % len(corners)]
                    sub = pts[a : b + 1] if b > a else np.vstack([pts[a:], pts[: b + 1]])
                    if len(sub) >= 3:
                        ls, acs, crs = _classify_chain_2x(sub, bw_dil2, gray2, closed=False, depth=depth + 1)
                        lines_out.extend(ls)
                        arcs_out.extend(acs)
                        circles_out.extend(crs)
                return lines_out, arcs_out, circles_out
            else:
                cuts = [0] + corners + [n - 1]
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b - a >= 2:
                        ls, acs, crs = _classify_chain_2x(pts[a : b + 1], bw_dil2, gray2, closed=False, depth=depth + 1)
                        lines_out.extend(ls)
                        arcs_out.extend(acs)
                        circles_out.extend(crs)
                return lines_out, arcs_out, circles_out

    # Smooth open curved segment (e.g. half-oval sink/toilet bowl) -> recursive poly-arc decomposition!
    if not closed and n >= 16 and _max_chord_dev(pts) >= 2.6:
        pa = _fit_polyarc_2x(pts, bw_dil2, gray2, depth=1)
        if pa:
            arcs_out.extend(pa)
            return lines_out, arcs_out, circles_out

    poly = cv2.approxPolyDP(pts.reshape(-1, 1, 2).astype(np.float32), epsilon=1.6, closed=closed).reshape(-1, 2)
    m = len(poly)
    rng = range(m) if (closed and m >= 3) else range(m - 1)
    for i in rng:
        p0, p1 = poly[i], poly[(i + 1) % m]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 4.4:
            lines_out.append((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
    return lines_out, arcs_out, circles_out


def _build_isolated_glyph_mask(gray: np.ndarray, tmask_b: np.ndarray) -> np.ndarray:
    """Mask tiny isolated disconnected blobs (max(w,h) <= 18px) floating far from CAD geometry.

    Crucially preserves tiny circular drains & fixture bowls sitting inside/near CAD fixtures
    (within 7px of any larger CAD component) while still rejecting unmasked isolated OCR glyphs!
    """
    ink = ((gray < 175) & (~tmask_b)).astype(np.uint8)
    ncc, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    big_lut = np.zeros(ncc, dtype=np.uint8)
    small_ids: list[int] = []
    for cid in range(1, ncc):
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) <= 18:
            small_ids.append(cid)
        else:
            big_lut[cid] = 1
    if not small_ids:
        return np.zeros_like(tmask_b, dtype=bool)
    big_mask = big_lut[labels]
    near_cad = cv2.dilate(big_mask, np.ones((15, 15), np.uint8)) > 0
    iso = np.zeros(ncc, dtype=bool)
    for cid in small_ids:
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub_c = labels[y : y + bh, x : x + bw] == cid
        if not bool((sub_c & near_cad[y : y + bh, x : x + bw]).any()):
            iso[cid] = True
    return iso[labels]


def _find_candidate_rois(
    gray: np.ndarray,
    exclude_mask: np.ndarray,
    lines: list[tuple[float, float, float, float]],
    arcs: list[dict[str, Any]],
    circles: list[tuple[float, float, float]],
    max_total_area: int = 1_550_000,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Locate compact residual-ink & dense-short-fixture ROIs for targeted 2x upscaling."""
    H, W = gray.shape
    cov = np.zeros((H, W), dtype=np.uint8)
    for x1, y1, x2, y2 in lines:
        cv2.line(cov, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, thickness=2)
    for cx, cy, r in circles:
        cv2.circle(cov, (int(round(cx)), int(round(cy))), max(1, int(round(r))), 1, thickness=2)
    for a in arcs:
        angs = np.linspace(a["a0"], a["a1"], max(10, int(a["r"] * math.radians(a["span_deg"])) + 2))
        xs = np.clip(np.round(a["cx"] + a["r"] * np.cos(angs)).astype(int), 0, W - 1)
        ys = np.clip(np.round(a["cy"] + a["r"] * np.sin(angs)).astype(int), 0, H - 1)
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(cov, [pts], False, 1, thickness=2)

    residual = (gray < 155) & (~exclude_mask) & (cov == 0)

    seed = np.zeros((H, W), dtype=np.uint8)
    seed[residual] = 1

    short_boxes = []
    for x1, y1, x2, y2 in lines:
        L = math.hypot(x2 - x1, y2 - y1)
        if 2.2 <= L <= 18.0:
            short_boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
    for a in arcs:
        if a["r"] <= 14.0:
            r = a["r"]
            short_boxes.append((a["cx"] - r, a["cy"] - r, a["cx"] + r, a["cy"] + r))

    if short_boxes:
        cell_cnt: dict[tuple[int, int], int] = collections.Counter()
        for x0, y0, x1, y1 in short_boxes:
            gx, gy = int(0.5 * (x0 + x1) // 20.0), int(0.5 * (y0 + y1) // 20.0)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cell_cnt[(gx + dx, gy + dy)] += 1
        for x0, y0, x1, y1 in short_boxes:
            gx, gy = int(0.5 * (x0 + x1) // 20.0), int(0.5 * (y0 + y1) // 20.0)
            if cell_cnt[(gx, gy)] >= 4:
                ix0, iy0 = max(0, int(x0) - 2), max(0, int(y0) - 2)
                ix1, iy1 = min(W, int(x1) + 3), min(H, int(y1) + 3)
                seed[iy0:iy1, ix0:ix1] = 1

    dil = cv2.dilate(seed, np.ones((11, 11), np.uint8))
    ncc, _labels, stats, _centroids = cv2.connectedComponentsWithStats(dil, connectivity=8)

    raw_rois: list[tuple[float, int, int, int, int]] = []
    pad = 8

    def _add_roi(rx0: int, ry0: int, rx1: int, ry1: int) -> None:
        res_px = int(residual[ry0:ry1, rx0:rx1].sum())
        ink_px = int(((gray[ry0:ry1, rx0:rx1] < 165) & (~exclude_mask[ry0:ry1, rx0:rx1])).sum())
        if ink_px < 28:
            return
        if res_px < 10 and ink_px < 90:
            return
        score = res_px * 2.0 + ink_px * 0.25
        raw_rois.append((score, rx0, ry0, rx1, ry1))

    for cid in range(1, ncc):
        x, y, bw, bh = (
            int(stats[cid, cv2.CC_STAT_LEFT]),
            int(stats[cid, cv2.CC_STAT_TOP]),
            int(stats[cid, cv2.CC_STAT_WIDTH]),
            int(stats[cid, cv2.CC_STAT_HEIGHT]),
        )
        if bw < 14 or bh < 14:
            continue
        if bw <= 220 and bh <= 220:
            _add_roi(max(0, x - pad), max(0, y - pad), min(W, x + bw + pad), min(H, y + bh + pad))
        elif min(bw, bh) >= 24 and bw <= 720 and bh <= 720:
            # Sub-tile large contiguous restroom/fixture rows (e.g. back-to-back bathrooms or sofa rows)
            # instead of dropping them, skipping any sub-tile without residual/seed ink!
            step = 156
            tsize = 180
            ys_t = list(range(y, max(y + 1, y + bh - tsize + 1), step))
            if not ys_t or ys_t[-1] + tsize < y + bh:
                ys_t.append(max(y, y + bh - tsize))
            xs_t = list(range(x, max(x + 1, x + bw - tsize + 1), step))
            if not xs_t or xs_t[-1] + tsize < x + bw:
                xs_t.append(max(x, x + bw - tsize))
            for ty in ys_t:
                ty1 = min(y + bh, ty + tsize)
                for tx in xs_t:
                    tx1 = min(x + bw, tx + tsize)
                    if seed[ty:ty1, tx:tx1].any():
                        _add_roi(max(0, tx - pad), max(0, ty - pad), min(W, tx1 + pad), min(H, ty1 + pad))

    raw_rois.sort(reverse=True)
    selected: list[tuple[int, int, int, int]] = []
    tot_area = 0
    for _sc, x0, y0, x1, y1 in raw_rois:
        a = (x1 - x0) * (y1 - y0)
        if tot_area + a > max_total_area:
            continue
        selected.append((x0, y0, x1, y1))
        tot_area += a
        if len(selected) >= 420:
            break
    return selected, residual


def _point_on_arc_dist(px: float, py: float, a: dict[str, Any]) -> tuple[float, bool]:
    dx, dy = px - a["cx"], py - a["cy"]
    r_d = abs(math.hypot(dx, dy) - a["r"])
    ang = math.atan2(dy, dx)
    a0, a1 = a["a0"], a["a1"]
    lo, hi = (a0, a1) if a0 <= a1 else (a1, a0)
    span_ok = False
    for k in (-2, -1, 0, 1, 2):
        ak = ang + k * 2.0 * math.pi
        if lo - 0.22 <= ak <= hi + 0.22:
            span_ok = True
            break
    return r_d, span_ok


def recover_micro_primitives_2x(
    gray: np.ndarray,
    tmask_b: np.ndarray,
    lines: list[tuple[float, float, float, float]],
    arcs: list[dict[str, Any]],
    circles: list[tuple[float, float, float]],
) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]], list[tuple[float, float, float]]]:
    """Run targeted 2x local ROI upscaling to recover micro-arcs, fillets, oval bowls, small rings & fixture lines."""
    H, W = gray.shape
    iso_glyph = _build_isolated_glyph_mask(gray, tmask_b)
    exclude_mask = tmask_b | iso_glyph

    rois, residual_1x = _find_candidate_rois(gray, exclude_mask, lines, arcs, circles)
    if not rois:
        return lines, arcs, circles

    ink_1x_dil = cv2.dilate(((gray < 175) & (~exclude_mask)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    cand_arcs: list[dict[str, Any]] = []
    cand_circles: list[tuple[float, float, float]] = []
    cand_lines: list[tuple[float, float, float, float]] = []

    for x0, y0, x1, y1 in rois:
        crop_g = gray[y0:y1, x0:x1]
        crop_e = exclude_mask[y0:y1, x0:x1]
        ch, cw = crop_g.shape
        g2 = cv2.resize(crop_g, (cw * 2, ch * 2), interpolation=cv2.INTER_CUBIC)
        e2 = cv2.resize(crop_e.astype(np.uint8), (cw * 2, ch * 2), interpolation=cv2.INTER_NEAREST) > 0

        bw_r2 = _dark_ridge_2x(g2) & (~e2)
        if bw_r2.sum() < 16:
            continue
        bw_dil2 = cv2.dilate(((g2 < 180) & (~e2)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ske2 = skeletonize(bw_r2)
        if ske2.sum() < 8:
            continue
        g_sk = sknw.build_sknw(ske2, multi=True, iso=False, ring=True, full=False)
        chains2 = _trace_chains_2x(g_sk)

        def to1x(vx: float, vy: float) -> tuple[float, float]:
            return (0.5 * (vx + 0.5) - 0.5 + x0, 0.5 * (vy + 0.5) - 0.5 + y0)

        for pts2, closed2 in chains2:
            ls2, acs2, crs2 = _classify_chain_2x(pts2, bw_dil2, g2, closed=closed2)
            for a2 in acs2:
                cx1, cy1 = to1x(a2["cx"], a2["cy"])
                r1 = 0.5 * a2["r"]
                if not (1.3 <= r1 <= 18.0):
                    continue
                sx1, sy1 = cx1 + r1 * math.cos(a2["a0"]), cy1 + r1 * math.sin(a2["a0"])
                ex1, ey1 = cx1 + r1 * math.cos(a2["a1"]), cy1 + r1 * math.sin(a2["a1"])
                if (
                    min(sx1 - x0, x1 - sx1, sy1 - y0, y1 - sy1) < 1.5
                    and min(ex1 - x0, x1 - ex1, ey1 - y0, y1 - ey1) < 1.5
                ):
                    continue
                n_s = max(9, int(round(r1 * math.radians(a2["span_deg"]))) + 2)
                angs = np.linspace(a2["a0"], a2["a1"], n_s)
                xs = np.clip(np.round(cx1 + r1 * np.cos(angs)).astype(int), 0, W - 1)
                ys = np.clip(np.round(cy1 + r1 * np.sin(angs)).astype(int), 0, H - 1)
                if float(ink_1x_dil[ys, xs].mean()) < 0.88:
                    continue
                cand_arcs.append({
                    "cx": cx1,
                    "cy": cy1,
                    "r": r1,
                    "a0": a2["a0"],
                    "a1": a2["a1"],
                    "span_deg": a2["span_deg"],
                    "sweep": a2["sweep"],
                    "large": a2["large"],
                    "sx": sx1,
                    "sy": sy1,
                    "ex": ex1,
                    "ey": ey1,
                    "npts": a2["npts"],
                    "mode": a2.get("mode", "open"),
                })
            for cx2, cy2, r2 in crs2:
                cx1, cy1 = to1x(cx2, cy2)
                r1 = 0.5 * r2
                if not (1.3 <= r1 <= 7.0):
                    continue
                ix1, iy1 = int(np.clip(round(cx1), 0, W - 1)), int(np.clip(round(cy1), 0, H - 1))
                if r1 >= 2.2 and gray[iy1, ix1] < 155:
                    continue
                angs = np.radians(np.arange(0, 360, 15))
                xs = np.clip(np.round(cx1 + r1 * np.cos(angs)).astype(int), 0, W - 1)
                ys = np.clip(np.round(cy1 + r1 * np.sin(angs)).astype(int), 0, H - 1)
                if float(ink_1x_dil[ys, xs].mean()) < 0.90:
                    continue
                cand_circles.append((cx1, cy1, r1))
            for lx1, ly1, lx2, ly2 in ls2:
                p1x, p1y = to1x(lx1, ly1)
                p2x, p2y = to1x(lx2, ly2)
                L1 = math.hypot(p2x - p1x, p2y - p1y)
                if not (2.3 <= L1 <= 18.0):
                    continue
                if (
                    min(p1x - x0, x1 - p1x, p1y - y0, y1 - p1y) < 1.5
                    or min(p2x - x0, x1 - p2x, p2y - y0, y1 - p2y) < 1.5
                ):
                    continue
                cand_lines.append((p1x, p1y, p2x, p2y))

    cov_curve = np.zeros((H, W), dtype=np.uint8)
    cov_dir = [np.zeros((H, W), dtype=np.uint8) for _ in range(4)]

    def dir_bin(x1, y1, x2, y2):
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        return int(((ang + 22.5) % 180.0) // 45.0)

    for cx, cy, r in circles:
        cv2.circle(cov_curve, (int(round(cx)), int(round(cy))), max(1, int(round(r))), 1, thickness=4)
    for a in arcs:
        angs = np.linspace(a["a0"], a["a1"], max(10, int(a["r"] * math.radians(a["span_deg"])) + 2))
        xs = np.clip(np.round(a["cx"] + a["r"] * np.cos(angs)).astype(int), 0, W - 1)
        ys = np.clip(np.round(a["cy"] + a["r"] * np.sin(angs)).astype(int), 0, H - 1)
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(cov_curve, [pts], False, 1, thickness=2)
    cov_lines_1x = np.zeros((H, W), dtype=np.uint8)
    cov_long_3 = np.zeros((H, W), dtype=np.uint8)
    cov_dir_long = [np.zeros((H, W), dtype=np.uint8) for _ in range(4)]
    for x1, y1, x2, y2 in lines:
        b = dir_bin(x1, y1, x2, y2)
        p0, p1 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
        cv2.line(cov_dir[b], p0, p1, 1, thickness=2)
        cv2.line(cov_lines_1x, p0, p1, 1, thickness=2)
        L = math.hypot(x2 - x1, y2 - y1)
        if L >= 15.0:
            cv2.line(cov_dir_long[b], p0, p1, 1, thickness=4)
        if L >= 20.0:
            cv2.line(cov_long_3, p0, p1, 1, thickness=3)

    cell = 24.0
    short_line_grid: dict[tuple[int, int], list[int]] = {}
    short_line_lens: dict[int, float] = {}
    for li, (x1, y1, x2, y2) in enumerate(lines):
        L = math.hypot(x2 - x1, y2 - y1)
        if L <= 22.0:
            short_line_lens[li] = L
            gx0, gy0 = int(min(x1, x2) // cell), int(min(y1, y2) // cell)
            gx1, gy1 = int(max(x1, x2) // cell), int(max(y1, y2) // cell)
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    short_line_grid.setdefault((gx, gy), []).append(li)

    out_circles = list(circles)
    out_arcs = list(arcs)
    replaced_line_ids: set[int] = set()

    for cx, cy, r in sorted(cand_circles, key=lambda c: -c[2]):
        if any(math.hypot(cx - u[0], cy - u[1]) < max(2.5, 0.25 * max(r, u[2])) and abs(r - u[2]) < max(1.8, 0.3 * max(r, u[2])) for u in out_circles):
            continue
        angs = np.radians(np.arange(0, 360, 15))
        xs = np.clip(np.round(cx + r * np.cos(angs)).astype(int), 0, W - 1)
        ys = np.clip(np.round(cy + r * np.sin(angs)).astype(int), 0, H - 1)
        if float((cov_curve[ys, xs] == 0).mean()) < 0.50:
            continue
        res_hits = int(residual_1x[ys, xs].sum())
        to_rep = []
        gx0, gy0 = int((cx - r - 2) // cell), int((cy - r - 2) // cell)
        gx1, gy1 = int((cx + r + 2) // cell), int((cy + r + 2) // cell)
        seen_l: set[int] = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for li in short_line_grid.get((gx, gy), ()):
                    if li in seen_l or li in replaced_line_ids or short_line_lens[li] > 2.2 * r + 3.0:
                        continue
                    seen_l.add(li)
                    lx1, ly1, lx2, ly2 = lines[li]
                    mx, my = 0.5 * (lx1 + lx2), 0.5 * (ly1 + ly2)
                    if max(
                        abs(math.hypot(lx1 - cx, ly1 - cy) - r),
                        abs(math.hypot(mx - cx, my - cy) - r),
                        abs(math.hypot(lx2 - cx, ly2 - cy) - r),
                    ) <= 1.8:
                        to_rep.append(li)
        if res_hits >= 3 or len(to_rep) >= 2:
            out_circles.append((cx, cy, r))
            replaced_line_ids.update(to_rep)
            cv2.circle(cov_curve, (int(round(cx)), int(round(cy))), max(1, int(round(r))), 1, thickness=3)

    for a in sorted(cand_arcs, key=lambda x: -x["r"] * x["span_deg"]):
        r = a["r"]
        n_s = max(10, int(round(r * math.radians(a["span_deg"]))) + 2)
        angs = np.linspace(a["a0"], a["a1"], n_s)
        xs = np.clip(np.round(a["cx"] + r * np.cos(angs)).astype(int), 0, W - 1)
        ys = np.clip(np.round(a["cy"] + r * np.sin(angs)).astype(int), 0, H - 1)
        uncov_c = cov_curve[ys, xs] == 0
        if float(uncov_c.mean()) < 0.45 or int(uncov_c.sum()) < 3:
            continue
        res_hits = int(residual_1x[ys, xs].sum())

        ax0, ay0 = float(xs.min()) - 2.0, float(ys.min()) - 2.0
        ax1, ay1 = float(xs.max()) + 2.0, float(ys.max()) + 2.0
        gx0, gy0 = int(ax0 // cell), int(ay0 // cell)
        gx1, gy1 = int(ax1 // cell), int(ay1 // cell)
        to_rep = []
        seen_l = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for li in short_line_grid.get((gx, gy), ()):
                    if li in seen_l or li in replaced_line_ids:
                        continue
                    seen_l.add(li)
                    lx1, ly1, lx2, ly2 = lines[li]
                    mx, my = 0.5 * (lx1 + lx2), 0.5 * (ly1 + ly2)
                    d1, ok1 = _point_on_arc_dist(lx1, ly1, a)
                    dm, okm = _point_on_arc_dist(mx, my, a)
                    d2, ok2 = _point_on_arc_dist(lx2, ly2, a)
                    if ok1 and okm and ok2 and max(d1, dm, d2) <= 1.90:
                        to_rep.append(li)

        # Strict precision-first micro-arc acceptance:
        # Reject non-fillet 2x arcs sitting mostly on top of long (>=20px) straight 1x walls/beams/rebar!
        mode_a = a.get("mode", "open")
        on_long_frac = float((cov_long_3[ys, xs] > 0).mean())
        if mode_a != "fillet" and on_long_frac >= 0.55:
            continue
        uncov_line_frac = float((cov_lines_1x[ys, xs] == 0).mean())
        accept = False
        if len(to_rep) >= 2:
            accept = True
        elif mode_a == "fillet" and (res_hits >= 2 or len(to_rep) >= 1):
            accept = True
        elif res_hits >= 3 and uncov_line_frac >= 0.45:
            accept = True
        elif mode_a == "oval" and on_long_frac <= 0.25 and (len(to_rep) >= 1 or res_hits >= 2):
            accept = True
        if accept:
            out_arcs.append(a)
            replaced_line_ids.update(to_rep)
            pts = np.column_stack([xs, ys]).reshape(-1, 1, 2).astype(np.int32)
            cv2.polylines(cov_curve, [pts], False, 1, thickness=2)

    out_lines = [l for idx, l in enumerate(lines) if idx not in replaced_line_ids]
    cov_all = cov_curve.copy()
    for x1, y1, x2, y2 in out_lines:
        cv2.line(cov_all, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, thickness=2)

    for x1, y1, x2, y2 in sorted(cand_lines, key=lambda l: -math.hypot(l[2] - l[0], l[3] - l[1])):
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 2.4:
            continue
        n = max(5, int(math.ceil(L)) + 1)
        xs = np.clip(np.round(np.linspace(x1, x2, n)).astype(int), 0, W - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, n)).astype(int), 0, H - 1)
        if float(ink_1x_dil[ys, xs].mean()) < 0.90:
            continue
        b = dir_bin(x1, y1, x2, y2)
        # Reject parallel edge-ghost fragments hugging 3-4px thick long (>=15px) 1x strokes!
        if float((cov_dir_long[b][ys, xs] > 0).mean()) >= 0.55:
            continue
        same_cov = (cov_dir[b][ys, xs] > 0) | (cov_curve[ys, xs] > 0)
        if float((~same_cov).mean()) < 0.55 or int((~same_cov).sum()) < 3:
            continue
        if int((residual_1x[ys, xs] & (cov_all[ys, xs] == 0)).sum()) < 3:
            continue
        out_lines.append((x1, y1, x2, y2))
        p0, p1 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
        cv2.line(cov_dir[b], p0, p1, 1, thickness=2)
        cv2.line(cov_all, p0, p1, 1, thickness=2)

    return out_lines, out_arcs, out_circles
