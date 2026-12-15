"""Multi-Instance Median Consensus Block & 4x Vectorization Engine (P0).

100% general, zero-training, zero-hardcoding CAD block reconstruction:
1. Discovers repeatable compact CAD block exemplars from already-confirmed classes on the drawing.
2. Locates all matching instances across the grid-peeled, text-masked canvas via coarse-to-fine
   D4-symmetric NCC + quadratic sub-pixel peak refinement + bidirectional ink verification.
3. Aligns all matched raw grayscale patches back into canonical orientation via sub-pixel affine
   warping and computes a pixel-wise median consensus prototype (eliminating crossing grid lines,
   dimension text, and single-instance clutter).
4. Vectorizes the single ultra-clean consensus prototype at 4x bicubic resolution (supporting
   nested/single smooth ellipses, plumbing drains/circular rims, rounded corner fillets, smooth
   open arcs, and LSQ lines).
5. Rigidly transforms the clean vector block back onto all verified instances on the canvas.
"""

from __future__ import annotations

import collections
import math
from typing import Any

import cv2
import numpy as np
import sknw
from skimage.morphology import skeletonize

from micro_arc import _fit_circle_kasa, _max_chord_dev, _trace_chains_2x, _two_seg_err_stats
from self_template import (
    BLOCK_MINING_SPECS,
    PROTECTED_CLASSES,
    _box_iou,
)

# Repeatable architectural CAD fixture/furniture classes eligible for median-consensus vectorization
CONSENSUS_CLASSES: tuple[str, ...] = (
    "urinal",
    "squat_toilet",
    "sink",
    "toilet",
    "chair",
    "bathtub",
    "sofa",
    "table",
    "bed",
)

# Classes whose high-NCC consensus match can reclaim a mislabeled non-protected fixture
RECLAIM_THR: dict[str, float] = {
    "sink": 0.85,
    "toilet": 0.84,
    "squat_toilet": 0.86,
    "urinal": 0.84,
    "bathtub": 0.84,
    "chair": 0.86,
    "sofa": 0.85,
    "bed": 0.86,
}

# Which semantic classes a given class `sem` is permitted to reclaim when NCC >= RECLAIM_THR[sem]
RECLAIM_FROM: dict[str, tuple[str, ...]] = {
    "toilet": ("squat_toilet", "other_plumbing_fixture"),
    "squat_toilet": ("other_plumbing_fixture",),
    "chair": ("bed", "sofa"),
    "sofa": ("chair", "bed"),
    "bed": ("sofa", "chair"),
}

# Plumbing classes where isolated 1-2 interior dots represent true drain/valve circles
DRAIN_CLASSES: frozenset[str] = frozenset({"sink", "bathtub", "urinal"})


def _apply_d4_img(img: np.ndarray, flip_x: bool, rot_k: int) -> np.ndarray:
    out = img[:, ::-1] if flip_x else img
    if rot_k:
        out = np.rot90(out, rot_k)
    return np.ascontiguousarray(out)


def _inv_d4_img(img_t: np.ndarray, flip_x: bool, rot_k: int) -> np.ndarray:
    out = np.rot90(img_t, (4 - rot_k) % 4) if rot_k else img_t
    if flip_x:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def _fwd_d4_pt(x: float, y: float, tw: float, th: float, flip_x: bool, rot_k: int) -> tuple[float, float]:
    if flip_x:
        x = (tw - 1.0) - x
    if rot_k == 0:
        return x, y
    if rot_k == 1:
        return y, (tw - 1.0) - x
    if rot_k == 2:
        return (tw - 1.0) - x, (th - 1.0) - y
    return (th - 1.0) - y, x


def _generate_d4_ops(img: np.ndarray) -> list[tuple[bool, int, np.ndarray]]:
    """Return deduplicated D4 symmetry variants as `(flip_x, rot_k, variant_array)`."""
    raw: list[tuple[bool, int, np.ndarray]] = []
    for fx in (False, True):
        for rk in range(4):
            raw.append((fx, rk, _apply_d4_img(img, fx, rk)))

    kept: list[tuple[bool, int, np.ndarray]] = []
    kept_u: list[np.ndarray] = []
    for fx, rk, v in raw:
        vz = v - float(v.mean())
        vn = float(np.linalg.norm(vz))
        if vn < 1e-5:
            continue
        vu = vz / vn
        if any(kv.shape == v.shape and float((vu * ku).sum()) >= 0.94 for (_, _, kv), ku in zip(kept, kept_u)):
            continue
        kept.append((fx, rk, v))
        kept_u.append(vu)
    return kept


def _build_grid_peeled_ink(
    gray: np.ndarray,
    tmask: np.ndarray | None,
    prims: list[dict[str, Any]],
) -> np.ndarray:
    """Build grid-peeled, long-line-stripped & text-masked ink map (crossing strokes preserved)."""
    H, W = gray.shape[:2]
    inv = (255.0 - gray.astype(np.float32)) / 255.0
    if tmask is not None and tmask.shape == gray.shape:
        tm_dil = cv2.dilate((tmask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        inv[tm_dil] = 0.0

    lmask = np.zeros((H, W), dtype=np.uint8)
    for p in prims:
        if p.get("deleted") or p["type"] != "line":
            continue
        sem = (p.get("semantic") or "").strip()
        L = float(p.get("length", 0.0))
        if sem == "grid":
            x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
            if abs(x1 - x2) < 0.6:
                xc = int(round(x1))
                if 0 <= xc < W:
                    y_lo = max(0, int(min(y1, y2)))
                    y_hi = min(H, int(max(y1, y2)) + 1)
                    left_ok = (xc - 2 < 0) or (gray[y_lo:y_hi, xc - 2] > 225)
                    right_ok = (xc + 2 >= W) or (gray[y_lo:y_hi, xc + 2] > 225)
                    ys = np.arange(y_lo, y_hi)[left_ok & right_ok]
                    if len(ys):
                        lmask[ys, max(0, xc - 1) : min(W, xc + 2)] = 1
            elif abs(y1 - y2) < 0.6:
                yc = int(round(y1))
                if 0 <= yc < H:
                    x_lo = max(0, int(min(x1, x2)))
                    x_hi = min(W, int(max(x1, x2)) + 1)
                    top_ok = (yc - 2 < 0) or (gray[yc - 2, x_lo:x_hi] > 225)
                    bot_ok = (yc + 2 >= H) or (gray[yc + 2, x_lo:x_hi] > 225)
                    xs = np.arange(x_lo, x_hi)[top_ok & bot_ok]
                    if len(xs):
                        lmask[max(0, yc - 1) : min(H, yc + 2), xs] = 1
            else:
                cv2.line(lmask, (round(x1), round(y1)), (round(x2), round(y2)), 1, 2)
        elif L >= 180.0:
            cv2.line(lmask, (round(p["x1"]), round(p["y1"])), (round(p["x2"]), round(p["y2"])), 1, 2)

    inv[lmask > 0] = 0.0
    return cv2.GaussianBlur(inv, (3, 3), 0.75)


def _ellipse_4arcs_local(
    cx: float,
    cy: float,
    a: float,
    b: float,
    theta_rad: float,
    sem: str,
) -> list[dict[str, Any]]:
    """4-center circular arc approximation of an arbitrarily rotated ellipse (a >= b)."""
    if a < b:
        a, b = b, a
        theta_rad += math.pi / 2.0
    if a - b < 0.45:
        r = 0.5 * (a + b)
        out = []
        for k in range(4):
            ang0 = theta_rad + k * math.pi / 2.0
            ang1 = ang0 + math.pi / 2.0
            out.append({
                "type": "arc", "semantic": sem,
                "cx": cx, "cy": cy, "r": r,
                "a0": ang0, "a1": ang1, "span_deg": 90.0,
                "sx": cx + r * math.cos(ang0), "sy": cy + r * math.sin(ang0),
                "ex": cx + r * math.cos(ang1), "ey": cy + r * math.sin(ang1),
                "sweep": 1, "large": 0,
            })
        return out

    t = (a - b) / (2.0 - math.sqrt(2.0))
    r1 = max(0.8, a - t)
    r2 = b + t
    s = math.sqrt(0.5)
    jx = t + r1 * s
    jy = r1 * s
    co, si = math.cos(theta_rad), math.sin(theta_rad)

    def _rot(lx: float, ly: float) -> tuple[float, float]:
        return cx + lx * co - ly * si, cy + lx * si + ly * co

    pts_spec = [
        ((jx, -jy), (jx, jy), (t, 0.0), r1),
        ((jx, jy), (-jx, jy), (0.0, -t), r2),
        ((-jx, jy), (-jx, -jy), (-t, 0.0), r1),
        ((-jx, -jy), (jx, -jy), (0.0, t), r2),
    ]
    out = []
    for p0, p1, c_loc, r in pts_spec:
        sx, sy = _rot(*p0)
        ex, ey = _rot(*p1)
        acx, acy = _rot(*c_loc)
        a0 = math.atan2(sy - acy, sx - acx)
        a1 = math.atan2(ey - acy, ex - acx)
        da = (a1 - a0) % (2.0 * math.pi)
        out.append({
            "type": "arc",
            "semantic": sem,
            "cx": acx,
            "cy": acy,
            "r": r,
            "a0": a0,
            "a1": a0 + da,
            "span_deg": math.degrees(da),
            "sx": sx,
            "sy": sy,
            "ex": ex,
            "ey": ey,
            "sweep": 1,
            "large": int(da > math.pi),
        })
    return out


def _arc_chain_local(
    cx: float,
    cy: float,
    a: float,
    b: float,
    theta_rad: float,
    sem: str,
) -> list[dict[str, Any]]:
    """Piecewise circular arc approximation of an ellipse bounded by 0.2px sagitta."""
    co, si = math.cos(theta_rad), math.sin(theta_rad)
    rot = np.array([[co, -si], [si, co]])
    radii = np.array([a, b], dtype=np.float64)
    step = 2.0 * math.acos(max(-0.99, min(0.99, 1.0 - 0.2 / max(1.0, max(radii)))))
    n = 4 * max(2, math.ceil(math.pi / (2.0 * max(0.05, step))))
    t = np.linspace(0.0, 2.0 * math.pi, 2 * n + 1)
    pts = (np.column_stack((np.cos(t), np.sin(t))) * radii) @ rot.T + np.array([cx, cy])
    out = []
    for i in range(n):
        pa, pm, pb = pts[2 * i : 2 * i + 3]
        sides = np.array([pm - pa, pb - pa])
        det = np.linalg.det(sides)
        if abs(det) < 1e-8:
            continue
        origin = pa + np.linalg.solve(2.0 * sides, np.sum(sides ** 2, axis=1))
        r = float(np.linalg.norm(origin - pa))
        a0 = math.atan2(pa[1] - origin[1], pa[0] - origin[0])
        da = (math.atan2(pb[1] - origin[1], pb[0] - origin[0]) - a0) % (2.0 * math.pi)
        out.append({
            "type": "arc",
            "semantic": sem,
            "cx": float(origin[0]),
            "cy": float(origin[1]),
            "r": r,
            "a0": a0,
            "a1": a0 + da,
            "span_deg": math.degrees(da),
            "sx": float(pa[0]),
            "sy": float(pa[1]),
            "ex": float(pb[0]),
            "ey": float(pb[1]),
            "sweep": 1,
            "large": int(da > math.pi),
        })
    return out


def _dark_ridge_4x(gray4: np.ndarray) -> np.ndarray:
    """4-orientation dark-ridge stroke core extraction tuned for 4x bicubic consensus patches."""
    g = gray4.astype(np.int16)
    core = g < 92
    mid = (g >= 92) & (g < 176)

    hv1 = np.zeros_like(core)
    hv1[:, 1:-1] = (g[:, 1:-1] > g[:, :-2] + 10) & (g[:, 1:-1] > g[:, 2:] + 10)
    vv1 = np.zeros_like(core)
    vv1[1:-1, :] = (g[1:-1, :] > g[:-2, :] + 10) & (g[1:-1, :] > g[2:, :] + 10)
    d1 = np.zeros_like(core)
    d1[1:-1, 1:-1] = (g[1:-1, 1:-1] > g[:-2, :-2] + 12) & (g[1:-1, 1:-1] > g[2:, 2:] + 12)
    d2 = np.zeros_like(core)
    d2[1:-1, 1:-1] = (g[1:-1, 1:-1] > g[:-2, 2:] + 12) & (g[1:-1, 1:-1] > g[2:, :-2] + 12)

    hv3 = np.zeros_like(core)
    hv3[:, 3:-3] = (
        (g[:, 3:-3] > 112)
        & ((g[:, :-6] < 80) | (g[:, 1:-5] < 80) | (g[:, 2:-4] < 80))
        & ((g[:, 4:-2] < 80) | (g[:, 5:-1] < 80) | (g[:, 6:] < 80))
    )
    vv3 = np.zeros_like(core)
    vv3[3:-3, :] = (
        (g[3:-3, :] > 112)
        & ((g[:-6, :] < 80) | (g[1:-5, :] < 80) | (g[2:-4, :] < 80))
        & ((g[4:-2, :] < 80) | (g[5:-1, :] < 80) | (g[6:, :] < 80))
    )
    valley = hv1 | vv1 | d1 | d2 | hv3 | vv3
    return core | (mid & (~valley))


def _fit_lsq_line(pts: np.ndarray) -> tuple[float, float, float, float]:
    n = len(pts)
    if n < 5:
        return float(pts[0, 0]), float(pts[0, 1]), float(pts[-1, 0]), float(pts[-1, 1])
    trim = 2 if n >= 14 else 1
    core = pts[trim : n - trim]
    mean = core.mean(axis=0)
    c = core - mean
    _, eigvecs = np.linalg.eigh(c.T @ c)
    u = eigvecs[:, 1]
    t0 = float((pts[0] - mean) @ u)
    t1 = float((pts[-1] - mean) @ u)
    p0 = mean + t0 * u
    p1 = mean + t1 * u
    return float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])


def _decompose_4x_chain(
    pts: np.ndarray,
    bw_dil4: np.ndarray,
    gray4: np.ndarray,
    closed: bool,
) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]]]:
    """Decompose a 4x consensus skeleton chain into crisp lines, fillets, and smooth circular arcs."""
    lines_out: list[tuple[float, float, float, float]] = []
    arcs_out: list[dict[str, Any]] = []
    n = len(pts)
    if n < 6:
        return lines_out, arcs_out

    H4, W4 = gray4.shape

    def _try_arc(sub: np.ndarray, min_span: float = 24.0, min_r: float = 5.5, max_r: float = 180.0) -> dict[str, Any] | None:
        if len(sub) < 9:
            return None
        d_dev = _max_chord_dev(sub)
        if d_dev < 2.2:
            return None
        fc = _fit_circle_kasa(sub)
        if fc is None:
            return None
        cx, cy, r, mres, xres = fc
        if not (min_r <= r <= max_r) or mres > 1.05 or xres > 2.4 or d_dev < max(2.2, 2.0 * xres):
            return None
        err2_max, err2_mean = _two_seg_err_stats(sub)
        if err2_max < max(0.9, 1.2 * xres) or err2_mean < max(0.35, 1.30 * mres):
            return None
        angs = np.arctan2(sub[:, 1] - cy, sub[:, 0] - cx)
        unw = np.unwrap(angs)
        span_deg = math.degrees(abs(unw[-1] - unw[0]))
        if not (min_span <= span_deg <= 345.0):
            return None
        path_len = float(np.hypot(np.diff(sub[:, 0]), np.diff(sub[:, 1])).sum())
        arc_len = r * math.radians(span_deg)
        if arc_len < 12.0 or not (0.78 * arc_len <= path_len <= 1.25 * arc_len):
            return None
        diffs = np.diff(unw)
        sign = 1.0 if (unw[-1] > unw[0]) else -1.0
        if float((diffs * sign >= -0.14).mean()) < 0.88:
            return None
        a0, a1 = float(unw[0]), float(unw[-1])
        s_angs = np.linspace(a0, a1, max(16, int(round(arc_len / 2.0)) + 2))
        xs = np.clip(np.round(cx + r * np.cos(s_angs)).astype(int), 0, W4 - 1)
        ys = np.clip(np.round(cy + r * np.sin(s_angs)).astype(int), 0, H4 - 1)
        if float(bw_dil4[ys, xs].mean()) < 0.88:
            return None
        return {
            "cx": cx, "cy": cy, "r": r,
            "a0": a0, "a1": a1, "span_deg": span_deg,
            "sweep": 1 if sign > 0 else 0,
            "large": 1 if span_deg > 180.0 else 0,
            "sx": cx + r * math.cos(a0), "sy": cy + r * math.sin(a0),
            "ex": cx + r * math.cos(a1), "ey": cy + r * math.sin(a1),
        }

    pts_work = np.vstack([pts, pts[0:1]]) if (closed and n >= 16) else pts

    if not closed and 10 <= len(pts_work) <= 220:
        wa = _try_arc(pts_work, min_span=34.0)
        if wa is not None:
            arcs_out.append(wa)
            return lines_out, arcs_out

    nw = len(pts_work)
    if nw >= 14:
        k = 7
        angles = np.zeros(nw, dtype=float)
        if nw > 2 * k + 3:
            v1 = pts_work[k : nw - k] - pts_work[: nw - 2 * k]
            v2 = pts_work[2 * k :] - pts_work[k : nw - k]
            l1 = np.hypot(v1[:, 0], v1[:, 1])
            l2 = np.hypot(v2[:, 0], v2[:, 1])
            ok = (l1 >= 5.0) & (l2 >= 5.0)
            if ok.any():
                ca = np.clip((v1[ok, 0] * v2[ok, 0] + v1[ok, 1] * v2[ok, 1]) / (l1[ok] * l2[ok]), -1.0, 1.0)
                angles[np.flatnonzero(ok) + k] = np.degrees(np.arccos(ca))

        used = np.zeros(nw, dtype=bool)
        i = k
        while i < nw - k:
            if angles[i] >= 32.0:
                j = min(nw - k, i + k + 1)
                c_idx = i + int(np.argmax(angles[i:j]))
                for hw in (8, 12, 16, 22, 28):
                    i0, i1 = max(0, c_idx - hw), min(nw - 1, c_idx + hw)
                    if i1 - i0 < 12 or i0 < 6 or nw - 1 - i1 < 6:
                        continue
                    vin = pts_work[i0] - pts_work[i0 - 6]
                    vout = pts_work[i1 + 6] - pts_work[i1]
                    li, lo = math.hypot(*vin), math.hypot(*vout)
                    if li < 4.0 or lo < 4.0:
                        continue
                    den = vin[0] * vout[1] - vin[1] * vout[0]
                    if abs(den / (li * lo)) < 0.35:
                        continue
                    tin = ((pts_work[i1, 0] - pts_work[i0, 0]) * vout[1] - (pts_work[i1, 1] - pts_work[i0, 1]) * vout[0]) / den
                    vx = pts_work[i0, 0] + tin * vin[0]
                    vy = pts_work[i0, 1] + tin * vin[1]
                    if math.hypot(vx - pts_work[c_idx, 0], vy - pts_work[c_idx, 1]) < 3.2:
                        continue
                    fa = _try_arc(pts_work[i0 : i1 + 1], min_span=48.0, min_r=5.5, max_r=45.0)
                    if fa is not None and not used[i0 : i1 + 1].any():
                        arcs_out.append(fa)
                        used[i0 : i1 + 1] = True
                        break
                i = c_idx + k + 1
            else:
                i += 1

        idx = 0
        while idx < nw:
            while idx < nw and used[idx]:
                idx += 1
            s = idx
            while idx < nw and not used[idx]:
                idx += 1
            e = idx
            if e - s < 6:
                continue
            sub = pts_work[s:e]

            def _emit_sub(arr: np.ndarray, depth: int = 0) -> None:
                if len(arr) < 6:
                    return
                if _max_chord_dev(arr) < 2.3:
                    x1, y1, x2, y2 = _fit_lsq_line(arr)
                    if math.hypot(x2 - x1, y2 - y1) >= 7.0:
                        lines_out.append((x1, y1, x2, y2))
                    return
                ac = _try_arc(arr, min_span=28.0)
                if ac is not None:
                    arcs_out.append(ac)
                    return
                p0, p1 = arr[0], arr[-1]
                v = p1 - p0
                L = math.hypot(v[0], v[1])
                if L < 1e-6:
                    sp = int(np.argmax(np.hypot(arr[:, 0] - p0[0], arr[:, 1] - p0[1])))
                else:
                    sp = int(np.argmax(np.abs((arr[:, 0] - p0[0]) * v[1] - (arr[:, 1] - p0[1]) * v[0])))
                if depth < 4 and 4 <= sp <= len(arr) - 5:
                    _emit_sub(arr[: sp + 1], depth + 1)
                    _emit_sub(arr[sp:], depth + 1)
                else:
                    poly = cv2.approxPolyDP(arr.reshape(-1, 1, 2).astype(np.float32), 2.4, False).reshape(-1, 2)
                    for m in range(len(poly) - 1):
                        x1, y1 = float(poly[m, 0]), float(poly[m, 1])
                        x2, y2 = float(poly[m + 1, 0]), float(poly[m + 1, 1])
                        if math.hypot(x2 - x1, y2 - y1) >= 7.0:
                            lines_out.append((x1, y1, x2, y2))

            _emit_sub(sub, 0)

    return lines_out, arcs_out


def vectorize_consensus_4x(
    consensus_gray: np.ndarray,
    sem: str,
    *,
    use_ellipse_4arcs: bool = False,
) -> list[dict[str, Any]]:
    """Vectorize a single ultra-clean median-consensus grayscale block at 4x resolution."""
    hc, wc = consensus_gray.shape[:2]
    pad = 4
    padded = cv2.copyMakeBorder(consensus_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    g4 = cv2.resize(padded, ((wc + 2 * pad) * 4, (hc + 2 * pad) * 4), interpolation=cv2.INTER_CUBIC)
    H4, W4 = g4.shape

    def to1x(x4: float, y4: float) -> tuple[float, float]:
        return (x4 + 0.5) / 4.0 - 0.5 - pad, (y4 + 0.5) / 4.0 - 0.5 - pad

    prims_out: list[dict[str, Any]] = []
    erased4 = np.zeros((H4, W4), dtype=np.uint8)

    # 1. Detect smooth nested or single ellipses on padded consensus
    bw1 = (padded < 175).astype(np.uint8)
    cnts, tree = cv2.findContours(bw1, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    ellipses: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for i, cc in enumerate(cnts):
        x, y, bw, bh = cv2.boundingRect(cc)
        if min(bw, bh) < 9 or len(cc) < 16:
            continue
        if tree[0, i, 3] >= 0:
            origin, diameters, theta = cv2.fitEllipse(cc)
            if min(diameters) <= 0:
                continue
            co, si = math.cos(math.radians(theta)), math.sin(math.radians(theta))
            radii = np.array(diameters) * 0.5
            radial = np.linalg.norm((cc[:, 0] - origin) @ np.array([[co, -si], [si, co]]) / radii, axis=1)
            keep = radial > 0.85
            if keep.mean() < 0.70:
                continue
            cc = cc[keep]
        center, axes, angle = cv2.fitEllipse(cc)
        if axes[0] < 8 or axes[1] > 2.1 * axes[0]:
            continue
        rad = math.radians(angle)
        co, si = math.cos(rad), math.sin(rad)
        rot = np.array([[co, -si], [si, co]])
        radii = np.array(axes) * 0.5
        rho = np.linalg.norm((cc[:, 0] - center) @ rot / radii, axis=1)
        if np.median(np.abs(rho - 1.0)) > 0.065 or np.percentile(np.abs(rho - 1.0), 85) > 0.14:
            continue
        ellipses[i] = (np.array(center) + 0.5, radii, rad)

    used_ell: set[int] = set()
    matched_ell: list[tuple[np.ndarray, np.ndarray, float]] = []
    for i, inner in ellipses.items():
        parent = int(tree[0, i, 3])
        if parent not in ellipses or tree[0, parent, 3] != -1:
            continue
        outer = ellipses[parent]
        child = int(tree[0, i, 2])
        if child in ellipses and np.all(inner[1] > 0.85 * outer[1]):
            hole = int(tree[0, child, 2])
            if hole in ellipses:
                rim, bowl = ellipses[child], ellipses[hole]
                r_out = (outer[1] + inner[1]) * 0.5
                r_in = (rim[1] + bowl[1]) * 0.5
                if np.all((0.46 * r_out < r_in) & (r_in < 0.92 * r_out)) and np.linalg.norm(rim[0] - outer[0]) < 0.25 * max(r_out):
                    matched_ell.extend([(outer[0] - pad, r_out, outer[2]), (rim[0] - pad, r_in, rim[2])])
                    used_ell.update([i, parent, child, hole])
                    continue
        ratio = inner[1] / outer[1]
        if np.all((0.46 < ratio) & (ratio < 0.92)) and np.linalg.norm(inner[0] - outer[0]) < 0.25 * max(outer[1]):
            matched_ell.extend([(outer[0] - pad, outer[1] - 0.4, outer[2]), (inner[0] - pad, inner[1] + 0.4, inner[2])])
            used_ell.update([i, parent])

    for i, ell in ellipses.items():
        if i in used_ell:
            continue
        parent = int(tree[0, i, 3])
        if parent in ellipses and np.all(ell[1] > 0.72 * ellipses[parent][1]):
            outer = ellipses[parent]
            c_mid = (outer[0] + ell[0]) * 0.5 - pad
            r_mid = (outer[1] + ell[1]) * 0.5
            used_ell.update([i, parent])
            if abs(r_mid[0] - r_mid[1]) <= 0.8 and r_mid.mean() >= 4.0:
                prims_out.append({
                    "type": "circle", "semantic": sem,
                    "cx": float(c_mid[0]), "cy": float(c_mid[1]), "r": float(r_mid.mean()),
                })
                cv2.circle(erased4, (round((c_mid[0] + pad) * 4), round((c_mid[1] + pad) * 4)), round(r_mid.mean() * 4), 1, 7)
            else:
                matched_ell.append((c_mid, r_mid, outer[2]))

    for c_e, r_e, th_e in matched_ell:
        if use_ellipse_4arcs:
            prims_out.extend(_ellipse_4arcs_local(float(c_e[0]), float(c_e[1]), float(r_e[0]), float(r_e[1]), float(th_e), sem))
        else:
            prims_out.extend(_arc_chain_local(float(c_e[0]), float(c_e[1]), float(r_e[0]), float(r_e[1]), float(th_e), sem))
        cv2.ellipse(
            erased4,
            (round((c_e[0] + pad) * 4), round((c_e[1] + pad) * 4)),
            (round(r_e[0] * 4), round(r_e[1] * 4)),
            math.degrees(th_e),
            0, 360, 1, 7,
        )

    # 2. Isolated drain/valve dots inside plumbing consensus (only when 1-2 dots, never furniture tuft dots!)
    if sem in DRAIN_CLASSES:
        n_cc, _, stats_cc, cents_cc = cv2.connectedComponentsWithStats((padded < 170).astype(np.uint8))
        dot_cands = []
        for k in range(1, n_cc):
            _x, _y, w, h, area = stats_cc[k]
            if 2 <= area <= 20 and abs(w - h) <= 1 and w <= 5 and h <= 5:
                cx, cy = float(cents_cc[k][0] + 0.5 - pad), float(cents_cc[k][1] + 0.5 - pad)
                if 1.0 <= cx <= wc - 1.0 and 1.0 <= cy <= hc - 1.0:
                    dot_cands.append((cx, cy, max(0.45, math.sqrt(area / math.pi) - 0.65)))
        if 1 <= len(dot_cands) <= 2:
            for cx, cy, r_dot in dot_cands:
                if not any(p["type"] == "circle" and math.hypot(p["cx"] - cx, p["cy"] - cy) < 3.0 for p in prims_out):
                    prims_out.append({"type": "circle", "semantic": sem, "cx": cx, "cy": cy, "r": r_dot})
                    cv2.circle(erased4, (round((cx + pad) * 4), round((cy + pad) * 4)), round(r_dot * 4) + 3, 1, -1)

    # 3. 4x dark-ridge skeletonization & chain decomposition
    bw_r4 = _dark_ridge_4x(g4) & (erased4 == 0)
    if int(bw_r4.sum()) >= 20:
        bw_dil4 = cv2.dilate((g4 < 180).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ske4 = skeletonize(bw_r4)
        if int(ske4.sum()) >= 12:
            g_sk = sknw.build_sknw(ske4, multi=True, iso=False, ring=True, full=False)
            chains4 = _trace_chains_2x(g_sk)
            raw_lines1: list[tuple[float, float, float, float]] = []
            for pts4, closed4 in chains4:
                ls4, acs4 = _decompose_4x_chain(pts4, bw_dil4, g4, closed=closed4)
                for a4 in acs4:
                    cx1, cy1 = to1x(a4["cx"], a4["cy"])
                    r1 = a4["r"] / 4.0
                    sx1, sy1 = to1x(a4["sx"], a4["sy"])
                    ex1, ey1 = to1x(a4["ex"], a4["ey"])
                    if r1 < 1.2 or math.hypot(ex1 - sx1, ey1 - sy1) < 1.5:
                        continue
                    prims_out.append({
                        "type": "arc", "semantic": sem,
                        "cx": cx1, "cy": cy1, "r": r1,
                        "a0": a4["a0"], "a1": a4["a1"], "span_deg": a4["span_deg"],
                        "sweep": a4["sweep"], "large": a4["large"],
                        "sx": sx1, "sy": sy1, "ex": ex1, "ey": ey1,
                    })
                for x1_4, y1_4, x2_4, y2_4 in ls4:
                    p1x, p1y = to1x(x1_4, y1_4)
                    p2x, p2y = to1x(x2_4, y2_4)
                    if math.hypot(p2x - p1x, p2y - p1y) >= 1.8:
                        raw_lines1.append((p1x, p1y, p2x, p2y))

            snapped: list[tuple[float, float, float, float]] = []
            for x1, y1, x2, y2 in raw_lines1:
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                if dy <= max(0.55, 0.038 * dx):
                    ym = 0.5 * (y1 + y2)
                    snapped.append((min(x1, x2), ym, max(x1, x2), ym))
                elif dx <= max(0.55, 0.038 * dy):
                    xm = 0.5 * (x1 + x2)
                    snapped.append((xm, min(y1, y2), xm, max(y1, y2)))
                else:
                    snapped.append((x1, y1, x2, y2))

            merged: list[tuple[float, float, float, float]] = []
            for x1, y1, x2, y2 in sorted(snapped, key=lambda l: -math.hypot(l[2] - l[0], l[3] - l[1])):
                L = math.hypot(x2 - x1, y2 - y1)
                ux, uy = (x2 - x1) / L, (y2 - y1) / L
                nx, ny = -uy, ux
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
                dup = False
                for i, (qx1, qy1, qx2, qy2) in enumerate(merged):
                    qang = math.degrees(math.atan2(qy2 - qy1, qx2 - qx1)) % 180.0
                    da = abs(ang - qang)
                    if min(da, 180.0 - da) > 5.0:
                        continue
                    d_perp = abs(((0.5 * (qx1 + qx2) - x1) * nx) + ((0.5 * (qy1 + qy2) - y1) * ny))
                    if d_perp > 1.1:
                        continue
                    t1 = (qx1 - x1) * ux + (qy1 - y1) * uy
                    t2 = (qx2 - x1) * ux + (qy2 - y1) * uy
                    if max(t1, t2) >= -1.8 and min(t1, t2) <= L + 1.8:
                        t_lo, t_hi = min(0.0, t1, t2), max(L, t1, t2)
                        p_a = (x1 + t_lo * ux, y1 + t_lo * uy)
                        p_b = (x1 + t_hi * ux, y1 + t_hi * uy)
                        if min(t1, t2) > L or max(t1, t2) < 0.0:
                            ga = L if min(t1, t2) > L else max(t1, t2)
                            gb = min(t1, t2) if min(t1, t2) > L else 0.0
                            ns = max(3, int(abs(gb - ga)) + 1)
                            ts = np.linspace(ga, gb, ns)
                            gx = np.clip(np.round(x1 + ts * ux).astype(int), 0, wc - 1)
                            gy = np.clip(np.round(y1 + ts * uy).astype(int), 0, hc - 1)
                            if float((consensus_gray[gy, gx] < 180).mean()) < 0.65:
                                continue
                        merged[i] = (p_a[0], p_a[1], p_b[0], p_b[1])
                        dup = True
                        break
                if not dup:
                    merged.append((x1, y1, x2, y2))

            for x1, y1, x2, y2 in merged:
                prims_out.append({
                    "type": "line", "semantic": sem,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "length": math.hypot(x2 - x1, y2 - y1),
                })

    return prims_out


def _transform_prims_d4(
    proto_prims: list[dict[str, Any]],
    tw: int,
    th: int,
    flip_x: bool,
    rot_k: int,
    tx: float,
    ty: float,
) -> list[dict[str, Any]]:
    """Rigidly transform canonical consensus primitives back into full canvas coordinates."""
    out: list[dict[str, Any]] = []

    def xf(lx: float, ly: float) -> tuple[float, float]:
        nx, ny = _fwd_d4_pt(lx, ly, float(tw), float(th), flip_x, rot_k)
        return float(tx + nx), float(ty + ny)

    for p in proto_prims:
        t = p["type"]
        if t == "line":
            x1, y1 = xf(p["x1"], p["y1"])
            x2, y2 = xf(p["x2"], p["y2"])
            out.append({
                "type": "line", "semantic": p["semantic"],
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "length": math.hypot(x2 - x1, y2 - y1),
            })
        elif t == "circle":
            cx, cy = xf(p["cx"], p["cy"])
            out.append({
                "type": "circle", "semantic": p["semantic"],
                "cx": cx, "cy": cy, "r": float(p["r"]),
            })
        elif t == "arc":
            cx, cy = xf(p["cx"], p["cy"])
            sx, sy = xf(p["sx"], p["sy"])
            ex, ey = xf(p["ex"], p["ey"])
            a_mid = 0.5 * (p["a0"] + p["a1"])
            if abs(p["a1"] - p["a0"]) > math.pi and p["large"] == 0:
                a_mid += math.pi
            mx_l = p["cx"] + p["r"] * math.cos(a_mid)
            my_l = p["cy"] + p["r"] * math.sin(a_mid)
            mx, my = xf(mx_l, my_l)
            a0 = math.atan2(sy - cy, sx - cx)
            a1 = math.atan2(ey - cy, ex - cx)
            cross = (sx - cx) * (my - cy) - (sy - cy) * (mx - cx)
            sweep = 1 if cross >= 0.0 else 0
            da = (a1 - a0) % (2.0 * math.pi)
            if sweep == 0:
                da = -((a0 - a1) % (2.0 * math.pi))
            out.append({
                "type": "arc", "semantic": p["semantic"],
                "cx": cx, "cy": cy, "r": float(p["r"]),
                "a0": a0, "a1": a0 + da, "span_deg": abs(math.degrees(da)),
                "sx": sx, "sy": sy, "ex": ex, "ey": ey,
                "sweep": sweep, "large": int(p["large"]),
            })
    return out


def _cluster_rich_seeds(
    prims: list[dict[str, Any]],
    sem: str,
    spec: dict[str, Any],
    env: tuple[float, float, float, float],
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Group primitives of `sem` into single-instance seed boxes sorted by richness `(score, box)`."""
    max_s = float(spec["max_side"])
    min_s = float(spec["min_side"])
    comp_pids = []
    for pid, p in enumerate(prims):
        if p.get("deleted") or (p.get("semantic") or "").strip() != sem:
            continue
        bx0, by0, bx1, by1 = p["bbox"]
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        if not (env[0] - 25 <= cx <= env[2] + 25 and env[1] - 25 <= cy <= env[3] + 25):
            continue
        if max(bx1 - bx0, by1 - by0) <= max_s * 1.05:
            comp_pids.append(pid)
    if not comp_pids:
        return []

    pad = 4.0 if max_s > 60.0 else 2.5
    parent = {p: p for p in comp_pids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(comp_pids)):
        pa = comp_pids[i]
        ba = prims[pa]["bbox"]
        for j in range(i + 1, len(comp_pids)):
            pb = comp_pids[j]
            bb = prims[pb]["bbox"]
            if ba[2] + pad >= bb[0] and bb[2] + pad >= ba[0] and ba[3] + pad >= bb[1] and bb[3] + pad >= ba[1]:
                ra, rb = find(pa), find(pb)
                if ra != rb:
                    parent[ra] = rb

    groups: dict[int, list[int]] = collections.defaultdict(list)
    for pid in comp_pids:
        groups[find(pid)].append(pid)

    seeds: list[tuple[int, tuple[float, float, float, float]]] = []
    for grp in groups.values():
        n_arcs = sum(1 for p in grp if prims[p]["type"] in ("arc", "circle"))
        if sem == "table":
            if len(grp) < 6 and n_arcs == 0:
                continue
        elif len(grp) < 3 and not (sem == "sink" and n_arcs >= 2):
            continue
        x0 = min(prims[p]["bbox"][0] for p in grp)
        y0 = min(prims[p]["bbox"][1] for p in grp)
        x1 = max(prims[p]["bbox"][2] for p in grp)
        y1 = max(prims[p]["bbox"][3] for p in grp)
        bw, bh = x1 - x0, y1 - y0
        if sem == "squat_toilet" and max(bw, bh) / max(1e-6, min(bw, bh)) < 1.45:
            continue
        if min_s <= max(bw, bh) <= max_s and min(bw, bh) >= max(8.0, 0.32 * min_s):
            richness = len(grp) + 2 * n_arcs
            seeds.append((richness, (float(x0), float(y0), float(x1), float(y1))))
    seeds.sort(key=lambda x: -x[0])
    return seeds


def propose_consensus_blocks(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    tmask: np.ndarray | None,
    meta: dict[str, Any],
    *,
    use_ellipse_4arcs: bool = False,
    target_classes: set[str] | None = None,
) -> list[Any]:
    """Build Proposals from Multi-Instance Median Consensus Blocks + 4x Vectorization."""
    from cad_blocks import Proposal, supported, valid_patch

    if meta.get("drawing_type") != "architectural":
        return []
    H, W = gray.shape[:2]
    present = {
        (p.get("semantic") or "").strip()
        for p in prims
        if not p.get("deleted") and (p.get("semantic") or "").strip() in CONSENSUS_CLASSES
    }
    if target_classes is not None:
        present &= target_classes
    if not present:
        return []

    env_raw = meta.get("envelope")
    if isinstance(env_raw, (list, tuple)) and len(env_raw) == 4:
        env = (float(env_raw[0]), float(env_raw[1]), float(env_raw[2]), float(env_raw[3]))
    else:
        env = (0.0, 0.0, float(W), float(H))

    inv = _build_grid_peeled_ink(gray, tmask, prims)
    ex0 = max(0, int(math.floor(env[0])) - 25)
    ey0 = max(0, int(math.floor(env[1])) - 25)
    ex1 = min(W, int(math.ceil(env[2])) + 25)
    ey1 = min(H, int(math.ceil(env[3])) + 25)
    if ex1 - ex0 < 40 or ey1 - ey0 < 40:
        return []
    search_inv = np.ascontiguousarray(inv[ey0:ey1, ex0:ex1])
    sh_s, sw_s = search_inv.shape
    search_half = np.ascontiguousarray(cv2.resize(search_inv, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    sh_h, sw_h = search_half.shape

    cell = 64.0
    pgrid: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for idx, p in enumerate(prims):
        if p.get("deleted"):
            continue
        bx0, by0, bx1, by1 = p["bbox"]
        for gx in range(int(bx0 // cell), int(bx1 // cell) + 1):
            for gy in range(int(by0 // cell), int(by1 // cell) + 1):
                pgrid[(gx, gy)].append(idx)

    def _prims_near(bx0: float, by0: float, bx1: float, by1: float) -> list[int]:
        res: set[int] = set()
        for gx in range(int(bx0 // cell), int(bx1 // cell) + 1):
            for gy in range(int(by0 // cell), int(by1 // cell) + 1):
                res.update(pgrid.get((gx, gy), ()))
        return [i for i in sorted(res) if not prims[i].get("deleted")]

    props: list[Proposal] = []
    for sem in CONSENSUS_CLASSES:
        if sem not in present:
            continue
        spec = BLOCK_MINING_SPECS[sem]
        seeds = _cluster_rich_seeds(prims, sem, spec, env)
        if not seeds:
            continue

        min_s, max_s = float(spec["min_side"]), float(spec["max_side"])
        exemplars: list[np.ndarray] = []
        for _rich, (bx0, by0, bx1, by1) in seeds:
            ix0, iy0 = max(0, int(math.floor(bx0)) - 1), max(0, int(math.floor(by0)) - 1)
            ix1, iy1 = min(W, int(math.ceil(bx1)) + 2), min(H, int(math.ceil(by1)) + 2)
            raw_p = inv[iy0:iy1, ix0:ix1]
            ys, xs = np.where(raw_p > 0.16)
            if len(xs) < 18:
                continue
            ty0, ty1 = max(0, int(ys.min()) - 1), min(raw_p.shape[0], int(ys.max()) + 2)
            tx0, tx1 = max(0, int(xs.min()) - 1), min(raw_p.shape[1], int(xs.max()) + 2)
            patch = np.ascontiguousarray(raw_p[ty0:ty1, tx0:tx1].copy())
            th, tw = patch.shape
            if min(tw, th) < 11 or max(tw, th) > int(max_s) + 6 or max(tw, th) < int(min_s):
                continue
            if float(patch.mean()) < 0.038 or float(patch.std()) < 0.095:
                continue
            dup = False
            for ep in exemplars:
                eh, ew = ep.shape
                if (abs(tw - ew) <= max(4, int(0.18 * ew)) and abs(th - eh) <= max(4, int(0.18 * eh))) or (
                    abs(tw - eh) <= max(4, int(0.18 * eh)) and abs(th - ew) <= max(4, int(0.18 * ew))
                ):
                    for _, _, v in _generate_d4_ops(patch):
                        if min(v.shape[0], ep.shape[0]) >= 5:
                            vrs = cv2.resize(v, (ew, eh), interpolation=cv2.INTER_AREA)
                            if float(cv2.matchTemplate(vrs, ep, cv2.TM_CCOEFF_NORMED)[0, 0]) >= 0.78:
                                dup = True
                                break
                if dup:
                    break
            if not dup:
                exemplars.append(patch)
                if len(exemplars) >= 3:
                    break

        if not exemplars:
            continue

        base_thr = 0.77 if sem in ("urinal", "squat_toilet", "toilet", "sink") else 0.74
        seen_sem_boxes: list[tuple[float, float, float, float]] = []
        for patch in exemplars:
            th, tw = patch.shape
            use_half = min(tw, th) >= 24
            cands: list[tuple[float, float, float, bool, int, int, int]] = []
            for fx, rk, v in _generate_d4_ops(patch):
                vh, vw = v.shape
                if vh < 10 or vw < 10 or vh >= sh_s - 2 or vw >= sw_s - 2:
                    continue
                if use_half:
                    vh2, vw2 = max(6, vh // 2), max(6, vw // 2)
                    v_h = cv2.resize(v, (vw2, vh2), interpolation=cv2.INTER_AREA)
                    if vh2 >= sh_h - 1 or vw2 >= sw_h - 1:
                        continue
                    t_mean = float(v_h.mean())
                    res_h = cv2.matchTemplate(search_half, v_h, cv2.TM_CCOEFF_NORMED)
                    lmean = cv2.boxFilter(search_half, -1, (vw2, vh2), normalize=True, borderType=cv2.BORDER_CONSTANT)
                    oy, ox = vh2 // 2, vw2 // 2
                    lm_c = lmean[oy : oy + res_h.shape[0], ox : ox + res_h.shape[1]]
                    res_h[(lm_c < 0.52 * t_mean) | (lm_c > 1.90 * t_mean)] = 0.0
                    coarse_thr = base_thr - 0.10
                    if float(res_h.max()) < coarse_thr:
                        continue
                    ks = max(3, min(11, int(min(vw2, vh2) * 0.5) | 1))
                    dil = cv2.dilate(res_h, np.ones((ks, ks), np.uint8))
                    ys, xs = np.where((res_h >= coarse_thr) & (res_h >= dil - 1e-6))
                    for ry_h, rx_h in zip(ys.tolist(), xs.tolist()):
                        rx0 = max(0, rx_h * 2 - 4)
                        ry0 = max(0, ry_h * 2 - 4)
                        rx1 = min(sw_s, rx_h * 2 + vw + 5)
                        ry1 = min(sh_s, ry_h * 2 + vh + 5)
                        if rx1 - rx0 < vw + 2 or ry1 - ry0 < vh + 2:
                            continue
                        loc_res = cv2.matchTemplate(search_inv[ry0:ry1, rx0:rx1], v, cv2.TM_CCOEFF_NORMED)
                        my, mx = np.unravel_index(int(np.argmax(loc_res)), loc_res.shape)
                        sc = float(loc_res[my, mx])
                        if sc < base_thr:
                            continue
                        dx, dy = 0.0, 0.0
                        if 0 < mx < loc_res.shape[1] - 1:
                            v0, v1, v2 = loc_res[my, mx - 1], loc_res[my, mx], loc_res[my, mx + 1]
                            den = v0 - 2.0 * v1 + v2
                            if abs(den) > 1e-6:
                                dx = float(np.clip(0.5 * (v0 - v2) / den, -0.5, 0.5))
                        if 0 < my < loc_res.shape[0] - 1:
                            v0, v1, v2 = loc_res[my - 1, mx], loc_res[my, mx], loc_res[my + 1, mx]
                            den = v0 - 2.0 * v1 + v2
                            if abs(den) > 1e-6:
                                dy = float(np.clip(0.5 * (v0 - v2) / den, -0.5, 0.5))
                        cands.append((sc, float(ex0 + rx0 + mx + dx), float(ey0 + ry0 + my + dy), fx, rk, vw, vh))
                else:
                    t_mean = float(v.mean())
                    res = cv2.matchTemplate(search_inv, v, cv2.TM_CCOEFF_NORMED)
                    lmean = cv2.boxFilter(search_inv, -1, (vw, vh), normalize=True, borderType=cv2.BORDER_CONSTANT)
                    oy, ox = vh // 2, vw // 2
                    lm_c = lmean[oy : oy + res.shape[0], ox : ox + res.shape[1]]
                    res[(lm_c < 0.55 * t_mean) | (lm_c > 1.80 * t_mean)] = 0.0
                    if float(res.max()) < base_thr:
                        continue
                    ks = max(5, min(15, int(min(vw, vh) * 0.55) | 1))
                    dil = cv2.dilate(res, np.ones((ks, ks), np.uint8))
                    ys, xs = np.where((res >= base_thr) & (res >= dil - 1e-6))
                    for ry, rx in zip(ys.tolist(), xs.tolist()):
                        sc = float(res[ry, rx])
                        dx, dy = 0.0, 0.0
                        if 0 < rx < res.shape[1] - 1:
                            v0, v1, v2 = res[ry, rx - 1], res[ry, rx], res[ry, rx + 1]
                            den = v0 - 2.0 * v1 + v2
                            if abs(den) > 1e-6:
                                dx = float(np.clip(0.5 * (v0 - v2) / den, -0.5, 0.5))
                        if 0 < ry < res.shape[0] - 1:
                            v0, v1, v2 = res[ry - 1, rx], res[ry, rx], res[ry + 1, rx]
                            den = v0 - 2.0 * v1 + v2
                            if abs(den) > 1e-6:
                                dy = float(np.clip(0.5 * (v0 - v2) / den, -0.5, 0.5))
                        cands.append((sc, float(ex0 + rx + dx), float(ey0 + ry + dy), fx, rk, vw, vh))

            if not cands:
                continue
            cands.sort(key=lambda c: -c[0])
            kept: list[tuple[float, float, float, bool, int, int, int]] = []
            for c in cands:
                sc, gx, gy, fx, rk, vw, vh = c
                box = (gx, gy, gx + vw, gy + vh)
                if any(_box_iou(box, (k[1], k[2], k[1] + k[5], k[2] + k[6])) > 0.25 for k in kept):
                    continue
                if any(_box_iou(box, sb) > 0.30 for sb in seen_sem_boxes):
                    continue
                kept.append(c)
                if len(kept) >= 48:
                    break

            if len(kept) < 2 or (len(kept) == 2 and kept[1][0] < 0.82):
                continue

            # Align matched raw patches into canonical frame and take pixel-wise MEDIAN
            aligned_stack: list[np.ndarray] = []
            for sc, gx, gy, fx, rk, vw, vh in kept:
                M = np.float32([[1.0, 0.0, -gx], [0.0, 1.0, -gy]])
                raw_crop = cv2.warpAffine(gray, M, (vw, vh), flags=cv2.INTER_LINEAR, borderValue=255)
                canon = _inv_d4_img(raw_crop, fx, rk)
                if canon.shape == (th, tw):
                    aligned_stack.append(canon)
            if len(aligned_stack) < 2:
                continue

            consensus_gray = np.median(np.stack(aligned_stack, axis=0), axis=0).astype(np.uint8)
            proto_ink_mask = consensus_gray < 175
            if int(proto_ink_mask.sum()) < 25:
                continue
            proto_prims = vectorize_consensus_4x(consensus_gray, sem, use_ellipse_4arcs=use_ellipse_4arcs)
            n_curves = sum(1 for p in proto_prims if p["type"] in ("arc", "circle"))
            if sem == "table" and len(proto_prims) < 6 and n_curves == 0:
                continue
            if len(proto_prims) < (1 if (sem == "table" and n_curves >= 1) else 3):
                continue

            # Instantiate clean prototype onto every ink-verified match on the drawing!
            proto_ink_dil = cv2.dilate(proto_ink_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            for idx_m, (sc, gx, gy, fx, rk, vw, vh) in enumerate(kept):
                if idx_m >= len(aligned_stack):
                    continue
                # Verify real ink overlap against canonical median prototype (>= 78% prototype strokes present)
                cand_ink = aligned_stack[idx_m] < 185
                cand_dil = cv2.dilate(cand_ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                if float(cand_dil[proto_ink_mask].mean()) < 0.78:
                    continue

                box = (gx - 1.5, gy - 1.5, gx + vw + 1.5, gy + vh + 1.5)
                near_ids = _prims_near(gx - 3.0, gy - 3.0, gx + vw + 3.0, gy + vh + 3.0)
                prot_conflict = False
                other_fix = 0
                remove_ids: list[int] = []
                max_span_box = max(vw, vh) * 1.15
                reclaim_t = RECLAIM_THR.get(sem, 0.88)

                for pid in near_ids:
                    p = prims[pid]
                    px0, py0, px1, py1 = p["bbox"]
                    if not (px0 >= gx - 3.0 and px1 <= gx + vw + 3.0 and py0 >= gy - 3.0 and py1 <= gy + vh + 3.0):
                        continue
                    pspan = max(px1 - px0, py1 - py0)
                    if pspan > max_span_box:
                        continue
                    ps = (p.get("semantic") or "").strip()
                    if ps in PROTECTED_CLASSES:
                        prot_conflict = True
                        break
                    if ps in (sem, ""):
                        remove_ids.append(pid)
                    elif ps == "wall":
                        if pspan <= min(vw, vh) * 0.90:
                            remove_ids.append(pid)
                    elif sc >= reclaim_t and ps in RECLAIM_FROM.get(sem, ()):
                        remove_ids.append(pid)
                    else:
                        other_fix += 1

                if prot_conflict or other_fix > 1:
                    continue
                has_same = any((prims[pid].get("semantic") or "").strip() == sem for pid in remove_ids)
                if not has_same and sc < 0.83:
                    continue

                inst_prims = _transform_prims_d4(proto_prims, tw, th, fx, rk, gx, gy)
                if not supported(ink, inst_prims, 0.62):
                    continue
                prop = Proposal(f"consensus_{sem}", box, inst_prims, remove_ids)
                if valid_patch(ink, prims, prop):
                    props.append(prop)
                    seen_sem_boxes.append((gx, gy, gx + vw, gy + vh))

    return props
