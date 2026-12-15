"""General 1D-Projection & RANSAC Staircase Reconstructor (P1).

100% general, zero-training, rotation-invariant CAD staircase reconstructor:
- Groups fragmented `stairs` primitives into full stairwell ROIs.
- De-rotates tilted staircases (e.g. 15-deg rotated plans) using the drawing's dominant axis angle.
- Finds evenly spaced tread steps via 1D projection + quadratic sub-pixel peak localization.
- Detects central handrail double-boxes or flight dividers and exact stairwell inner walls.
- Emits ink-verified treads, handrail frames, U-shaped directional walk-lines, and RANSAC
  diagonal cut-break lines, gated by local rendered ink F1 non-regression.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from cad_blocks import Proposal, line, supported, valid_patch, within


def _dominant_angle_deg(prims: list[dict[str, Any]]) -> float:
    """Estimate dominant orthogonal plan angle in [-45, 45) from long lines (L >= 80px)."""
    hist = np.zeros(90, dtype=np.float64)
    for p in prims:
        if p.get("deleted") or p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if L < 80.0:
            continue
        ang = math.degrees(math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"])) % 90.0
        b = int(round(ang)) % 90
        hist[b] += L
    if hist.max() <= 0.0:
        return 0.0
    best = float(np.argmax(hist))
    if best > 45.0:
        best -= 90.0
    return best


def _merge_stair_boxes(prims: list[dict[str, Any]], pad: float = 24.0) -> list[tuple[float, float, float, float]]:
    boxes = [
        list(p["bbox"])
        for p in prims
        if not p.get("deleted") and (p.get("semantic") or "").strip() == "stairs"
    ]
    if not boxes:
        return []
    while True:
        merged = False
        out: list[list[float]] = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                if a[0] <= b[2] + pad and b[0] <= a[2] + pad and a[1] <= b[3] + pad and b[1] <= a[3] + pad:
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(i)
                    merged = True
                else:
                    i += 1
            out.append(a)
        boxes = out
        if not merged:
            break
    return [(b[0], b[1], b[2], b[3]) for b in boxes if min(b[2] - b[0], b[3] - b[1]) >= 36.0]


def _find_peaks_1d(prof: np.ndarray, thr: float, min_dist: int) -> list[float]:
    if len(prof) < 3:
        return []
    pks: list[tuple[float, float]] = []
    for i in range(1, len(prof) - 1):
        v = float(prof[i])
        if v >= thr and v >= prof[i - 1] and v >= prof[i + 1]:
            den = float(prof[i - 1] - 2.0 * prof[i] + prof[i + 1])
            off = 0.5 * float(prof[i - 1] - prof[i + 1]) / den if abs(den) > 1e-6 else 0.0
            pks.append((float(i) + float(np.clip(off, -0.5, 0.5)), v))
    pks.sort(key=lambda z: -z[1])
    kept: list[tuple[float, float]] = []
    for pos, val in pks:
        if all(abs(pos - kp) >= min_dist for kp, _ in kept):
            kept.append((pos, val))
    return sorted(p[0] for p in kept)


def _find_runs_1d(arr: np.ndarray, gap: int = 2, min_len: int = 8) -> list[tuple[int, int]]:
    if len(arr) == 0:
        return []
    padded = np.concatenate([[0], arr.astype(np.uint8), [0]])
    d = np.diff(padded)
    ss = np.where(d == 1)[0]
    ee = np.where(d == -1)[0]
    if len(ss) == 0:
        return []
    ms, me = [int(ss[0])], [int(ee[0])]
    for s, e in zip(ss[1:], ee[1:]):
        if int(s) - me[-1] <= gap:
            me[-1] = int(e)
        else:
            ms.append(int(s))
            me.append(int(e))
    return [(a, b) for a, b in zip(ms, me) if b - a >= min_len]


def _subpixel_h(im: np.ndarray, y_approx: float, x1: float, x2: float) -> float:
    H, W = im.shape
    y0 = max(0, int(round(y_approx)) - 2)
    y1 = min(H - 1, int(round(y_approx)) + 2)
    xa, xb = max(0, int(round(x1))), min(W, int(round(x2)))
    if xb - xa < 3 or y1 < y0:
        return float(y_approx)
    strip = 255.0 - im[y0 : y1 + 1, xa:xb].astype(np.float64)
    ys = np.arange(y0, y1 + 1, dtype=np.float64)
    w_sum = strip.sum(axis=0)
    cmax = strip.max(axis=0)
    valid = (cmax > 85.0) & (w_sum < 540.0)
    if valid.sum() >= 3:
        return float(np.median((strip[:, valid] * ys[:, None]).sum(axis=0) / w_sum[valid]))
    return float(y_approx)


def _subpixel_v(im: np.ndarray, x_approx: float, y1: float, y2: float) -> float:
    return _subpixel_h(im.T, x_approx, y1, y2)


def _longest_regular_seq(vals: list[float]) -> tuple[list[float], float]:
    """Find the longest evenly-spaced subsequence (6.5 <= pitch <= 28.0 px)."""
    if len(vals) < 4:
        return [], 0.0
    best_seq: list[float] = []
    best_pitch = 0.0
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            p0 = vals[j] - vals[i]
            if not (6.5 <= p0 <= 28.0):
                if p0 > 28.0:
                    break
                continue
            seq = [vals[i], vals[j]]
            tol = max(2.2, 0.20 * p0)
            for k in range(j + 1, len(vals)):
                step = vals[k] - seq[-1]
                if abs(step - p0) <= tol:
                    seq.append(vals[k])
                    p0 = float(np.median(np.diff(seq)))
                elif step > p0 + tol:
                    # Allow skipping at most 1 occluded tread (2 * pitch)
                    if abs(step - 2.0 * p0) <= tol * 1.2:
                        seq.append(vals[k])
            if len(seq) > len(best_seq):
                best_seq = seq
                best_pitch = p0
    if len(best_seq) < 5:
        return [], 0.0
    diffs = np.diff(best_seq)
    single_diffs = diffs[diffs < 1.5 * best_pitch]
    if len(single_diffs) < 3 or float(np.std(single_diffs)) > 2.0:
        return [], 0.0
    return best_seq, float(np.median(single_diffs))


def _detect_treads_1d(im_clean: np.ndarray, x_lo: int, x_hi: int, y_lo: int, y_hi: int) -> tuple[list[float], float]:
    """Scan horizontal tread projections across left, right, and full-width strips."""
    w = x_hi - x_lo
    if w < 18 or y_hi - y_lo < 25:
        return [], 0.0
    bands = [
        (x_lo + 4, x_lo + max(14, int(0.42 * w))),
        (x_hi - max(14, int(0.42 * w)), x_hi - 4),
        (x_lo + 6, x_hi - 6),
    ]
    best_seq: list[float] = []
    best_pitch = 0.0
    for bx0, bx1 in bands:
        if bx1 - bx0 < 10:
            continue
        prof = (255.0 - im_clean[y_lo:y_hi, bx0:bx1].astype(np.float64)).mean(axis=1)
        pks = _find_peaks_1d(prof, thr=75.0, min_dist=6)
        raw = [_subpixel_h(im_clean, float(y_lo) + p, bx0, bx1) for p in pks]
        seq, pitch = _longest_regular_seq(raw)
        if len(seq) > len(best_seq):
            best_seq = seq
            best_pitch = pitch
    return best_seq, best_pitch


def _extract_canonical_stair(
    gray_c: np.ndarray,
    tmask_c: np.ndarray,
) -> tuple[list[tuple[float, float, float, float]], tuple[float, float, float, float]] | None:
    """Extract canonical stair lines in `gray_c` (treads horizontal, flight vertical).

    Returns `(lines_list, inner_bbox)` or None if no high-confidence stair geometry found.
    """
    H, W = gray_c.shape
    im_clean = gray_c.copy()
    im_clean[tmask_c] = 255

    treads, pitch = _detect_treads_1d(im_clean, 4, W - 4, 4, H - 4)
    if len(treads) < 5:
        return None

    ty0, ty1 = int(round(treads[0])), int(round(treads[-1]))
    if ty1 - ty0 < 20:
        return None

    # 1. Detect vertical inner stairwell faces & central handrail/divider across [ty0..ty1]
    v_prof = (255.0 - im_clean[ty0 : ty1 + 1, :].astype(np.float64)).mean(axis=0)
    all_vx = _find_peaks_1d(v_prof, thr=75.0, min_dist=2)
    if len(all_vx) < 2:
        return None

    # Distinguish true boundary walls from middle-of-flight walk-lines using tread-flank asymmetry:
    # A walk-line sits in the middle of treads (ink on BOTH left and right sides along treads);
    # the inner stairwell wall face has treads on its inner side ONLY.
    def _flank_cov(vx: float) -> tuple[float, float]:
        xi = int(round(vx))
        hits_l = 0
        hits_r = 0
        lx0, lx1 = max(0, xi - 14), max(0, xi - 4)
        rx0, rx1 = min(W, xi + 4), min(W, xi + 14)
        for ty in treads:
            yi = int(round(ty))
            yb0, yb1 = max(0, yi - 1), min(H, yi + 2)
            if lx1 - lx0 >= 4:
                if float((im_clean[yb0:yb1, lx0:lx1] < 180).any(axis=0).mean()) >= 0.65:
                    hits_l += 1
            if rx1 - rx0 >= 4:
                if float((im_clean[yb0:yb1, rx0:rx1] < 180).any(axis=0).mean()) >= 0.65:
                    hits_r += 1
        nt = float(len(treads))
        return hits_l / nt, hits_r / nt

    strong_vx = [x for x in all_vx if v_prof[min(W - 1, max(0, int(round(x))))] >= 95.0]
    if len(strong_vx) < 2:
        strong_vx = all_vx

    left_bounds = []
    right_bounds = []
    for x in strong_vx:
        fl, fr = _flank_cov(x)
        if x < 0.44 * W and fl < 0.38 and fr >= 0.60:
            left_bounds.append(x)
        if x > 0.56 * W and fr < 0.38 and fl >= 0.60:
            right_bounds.append(x)

    if left_bounds:
        x_wL = max(left_bounds)
    else:
        cand_l = [x for x in strong_vx if x < 0.28 * W]
        if not cand_l:
            cand_l = [x for x in strong_vx if x < 0.35 * W]
        if not cand_l:
            return None
        x_wL = max(cand_l)

    if right_bounds:
        x_wR = min(right_bounds)
    else:
        cand_r = [x for x in strong_vx if x > 0.72 * W]
        if not cand_r:
            cand_r = [x for x in strong_vx if x > 0.65 * W]
        if not cand_r:
            return None
        x_wR = min(cand_r)

    if x_wR - x_wL < 36.0:
        return None

    # Central handrail / divider cluster inside middle [30%..70%] of [x_wL .. x_wR]
    span_w = x_wR - x_wL
    mid_lo = x_wL + max(16.0, 0.30 * span_w)
    mid_hi = x_wR - max(16.0, 0.30 * span_w)
    mid_vx = [x for x in all_vx if mid_lo <= x <= mid_hi]

    # Group central vertical lines within <= 20px (typical 2-line or 4-line handrail loop)
    hr_lines: list[float] = []
    if mid_vx:
        mid_c = 0.5 * (x_wL + x_wR)
        best_cl: list[float] = []
        for i in range(len(mid_vx)):
            cl = [x for x in mid_vx[i:] if x - mid_vx[i] <= 20.0]
            if len(cl) >= 2 and (
                len(cl) > len(best_cl)
                or (len(cl) == len(best_cl) and abs(np.mean(cl) - mid_c) < abs(np.mean(best_cl) - mid_c))
            ):
                best_cl = cl
        if len(best_cl) >= 2:
            # Drop intermediate spurious center peaks if 5 peaks in a 4-line handrail box
            if len(best_cl) == 5:
                best_cl = [best_cl[0], best_cl[1], best_cl[3], best_cl[4]]
            hr_lines = [_subpixel_v(gray_c, x, ty0 + 4, ty1 - 4) for x in best_cl]

    lines_out: list[tuple[float, float, float, float]] = []

    # 2. Emit handrail double-box if 2 or 4 central handrail lines + caps found
    h_oL = h_oR = None
    if len(hr_lines) >= 2:
        h_oL, h_oR = hr_lines[0], hr_lines[-1]
        # Find top/bottom handrail horizontal caps near [ty0 - 12 .. ty1 + 12]
        cx_a = int(round(h_oL)) + 1
        cx_b = int(round(h_oR))
        cap_ys: list[float] = []
        if cx_b > cx_a + 1:
            cap_prof = (255.0 - im_clean[:, cx_a:cx_b].astype(np.float64)).mean(axis=1)
            cap_pks = _find_peaks_1d(cap_prof, thr=95.0, min_dist=2)
            cap_ys = [p for p in cap_pks if treads[0] - 12.0 <= p <= treads[-1] + 12.0]
        h_oT = cap_ys[0] if len(cap_ys) >= 2 else treads[0] - 0.3 * pitch
        h_oB = cap_ys[-1] if len(cap_ys) >= 2 else treads[-1] + 0.3 * pitch
        for hx in hr_lines:
            lines_out.append((hx, h_oT, hx, h_oB))
        if len(hr_lines) == 4 and len(cap_ys) >= 4:
            h_iL, h_iR = hr_lines[1], hr_lines[2]
            h_iT, h_iB = cap_ys[1], cap_ys[-2]
            lines_out.append((h_oL, h_oT, h_oR, h_oT))
            lines_out.append((h_oL, h_oB, h_oR, h_oB))
            lines_out.append((h_iL, h_iT, h_iR, h_iT))
            lines_out.append((h_iL, h_iB, h_iR, h_iB))
        elif len(cap_ys) >= 2:
            lines_out.append((h_oL, h_oT, h_oR, h_oT))
            lines_out.append((h_oL, h_oB, h_oR, h_oB))

    # 3. Emit exact ink-verified treads across each flight!
    # Also probe 1 tread above treads[0] and 1 tread below treads[-1] if regularly spaced
    cand_tys = list(treads)
    for extra_y in (treads[0] - pitch, treads[-1] + pitch):
        if 4.0 <= extra_y <= H - 5.0:
            cand_tys.append(extra_y)
    cand_tys.sort()

    flights = (
        [(x_wL, h_oL), (h_oR, x_wR)]
        if (h_oL is not None and h_oR is not None and h_oL - x_wL >= 18.0 and x_wR - h_oR >= 18.0)
        else [(x_wL, x_wR)]
    )
    tread_mask = np.zeros((H, W), dtype=bool)
    for ty in cand_tys:
        yi = int(round(ty))
        y_band_lo, y_band_hi = max(0, yi - 1), min(H, yi + 2)
        for fa, fb in flights:
            xa, xb = max(0, int(round(fa))), min(W, int(round(fb)))
            if xb - xa < 12:
                continue
            row_ink = (gray_c[y_band_lo:y_band_hi, xa:xb] < 175).any(axis=0)
            # Bridge tiny <=5px walk-line/cut-break slot when tread runs on both sides
            runs = _find_runs_1d(row_ink, gap=5, min_len=max(10, int(0.35 * (xb - xa))))
            for rs, re in runs:
                sx1, sx2 = float(xa + rs), float(xa + re)
                if abs(sx1 - fa) <= 3.5:
                    sx1 = fa
                if abs(sx2 - fb) <= 3.5:
                    sx2 = fb
                ty_ref = _subpixel_h(gray_c, ty, sx1 + 2.0, sx2 - 2.0)
                lines_out.append((sx1, ty_ref, sx2, ty_ref))
                ry = int(round(ty_ref))
                tread_mask[max(0, ry - 3) : min(H, ry + 4), max(0, int(sx1)) : min(W, int(sx2) + 1)] = True

    # 4. Walk-line legs + landing bar + diagonal cut-break via RANSAC on remaining stair pixels
    rem_mask = (gray_c < 170) & (~tmask_c) & (~tread_mask)
    # Mask outer stairwell walls and handrail
    for wx in [x_wL, x_wR] + hr_lines:
        xi = int(round(wx))
        rem_mask[:, max(0, xi - 3) : min(W, xi + 4)] = False

    # Walk-line vertical legs near the middle of each flight + horizontal landing bar
    walk_xs: list[float] = []
    wy_lo_clip = max(2, int(round(treads[0] - 2.3 * pitch)))
    wy_hi_clip = min(H - 2, int(round(treads[-1] + 2.3 * pitch)))
    for fa, fb in flights:
        mid_a = int(round(fa + 0.25 * (fb - fa)))
        mid_b = int(round(fa + 0.75 * (fb - fa)))
        if mid_b <= mid_a + 4:
            continue
        col_sum = rem_mask[max(0, ty0) : min(H, ty1 + 1), mid_a:mid_b].sum(axis=0)
        raw_sum = (gray_c[max(0, ty0) : min(H, ty1 + 1), mid_a:mid_b] < 175).sum(axis=0)
        if col_sum.max() >= max(10, int(0.14 * (ty1 - ty0))) and raw_sum.max() >= max(20, int(0.32 * (ty1 - ty0))):
            wx_approx = float(mid_a + int(np.argmax(col_sum)))
            wx_ref = _subpixel_v(gray_c, wx_approx, ty0, ty1)
            xi = int(round(wx_ref))
            col_ink = (gray_c[wy_lo_clip:wy_hi_clip, max(0, xi - 1) : min(W, xi + 2)] < 175).any(axis=1) & (
                ~tmask_c[wy_lo_clip:wy_hi_clip, xi]
            )
            for ya, yb in _find_runs_1d(col_ink, gap=3, min_len=16):
                gya, gyb = float(wy_lo_clip + ya), float(wy_lo_clip + yb)
                lines_out.append((wx_ref, gya, wx_ref, gyb))
                walk_xs.append(wx_ref)
                rem_mask[max(0, int(gya) - 2) : min(H, int(gyb) + 3), max(0, xi - 3) : min(W, xi + 4)] = False

    # Horizontal landing bar connecting walk legs (if 2 legs detected)
    if len(walk_xs) >= 2:
        wa, wb = min(walk_xs), max(walk_xs)
        if wb - wa >= 24.0:
            for band_y0, band_y1 in [(4, ty0 - 4), (ty1 + 4, H - 4)]:
                if band_y1 - band_y0 < 8:
                    continue
                h_prof = (255.0 - im_clean[band_y0:band_y1, int(wa) + 4 : int(wb) - 4].astype(np.float64)).mean(axis=1)
                hpks = _find_peaks_1d(h_prof, thr=85.0, min_dist=5)
                if hpks:
                    wy = _subpixel_h(im_clean, float(band_y0) + hpks[0], wa + 4, wb - 4)
                    yi = int(round(wy))
                    if float((gray_c[max(0, yi - 1) : min(H, yi + 2), int(wa) : int(wb) + 1] < 175).any(axis=0).mean()) >= 0.80:
                        lines_out.append((wa, wy, wb, wy))
                        rem_mask[max(0, yi - 3) : min(H, yi + 4), max(0, int(wa)) : min(W, int(wb) + 1)] = False

    # Diagonal / shallow cut-break lines inside each flight (or full width) via RANSAC on remaining pixels
    def _fit_cut_breaks(fa_c: float, fb_c: float) -> list[tuple[float, float, float, float]]:
        xa_c, xb_c = max(0, int(round(fa_c + 2))), min(W, int(round(fb_c - 2)))
        if xb_c - xa_c < 18:
            return []
        sub_b = rem_mask[max(0, ty0) : min(H, ty1 + 1), xa_c:xb_c]
        ys_d, xs_d = np.where(sub_b)
        if len(xs_d) < 14:
            return []
        gx = xs_d.astype(np.float64) + xa_c
        gy = ys_d.astype(np.float64) + ty0
        step = max(1, len(gx) // 60)
        best_in = (0, 0.0, 0.0)
        for i in range(0, len(gx), step):
            for j in range(i + step, len(gx), step):
                dx, dy = gx[j] - gx[i], gy[j] - gy[i]
                if abs(dx) < 14.0 or abs(dy) < 1.5:
                    continue
                ang = abs(math.degrees(math.atan2(dy, dx)))
                if not (1.5 <= ang <= 68.0):
                    continue
                m = dy / dx
                if abs(m * (fb_c - fa_c)) < 2.5:
                    continue
                c = gy[i] - m * gx[i]
                dist = np.abs(m * gx - gy + c) / math.hypot(m, 1.0)
                cnt = int((dist < 2.0).sum())
                if cnt > best_in[0]:
                    best_in = (cnt, m, c)
        min_inliers = max(14, int(0.32 * (fb_c - fa_c)))
        if best_in[0] < min_inliers:
            return []
        _, m, c = best_in
        dist = np.abs(m * gx - gy + c) / math.hypot(m, 1.0)
        inl = dist < 2.2
        if int(inl.sum()) < max(12, min_inliers - 2):
            return []
        m, c = np.polyfit(gx[inl], gy[inl], 1)
        if abs(m * (fb_c - fa_c)) < 2.5:
            return []
        norm = math.hypot(m, -1.0)
        x_s = np.linspace(fa_c + 1.0, fb_c - 1.0, max(14, int(fb_c - fa_c)))
        best_offsets: list[float] = []
        for off in np.linspace(-5.5, 5.5, 23):
            ys_s = np.clip(np.round(m * x_s + c + off * norm).astype(int), 0, H - 1)
            xs_s = np.clip(np.round(x_s).astype(int), 0, W - 1)
            if float((gray_c[ys_s, xs_s] < 170).mean()) >= 0.72:
                best_offsets.append(float(off))
        if not best_offsets:
            return []
        groups: list[list[float]] = []
        for o in best_offsets:
            if not groups or o - groups[-1][-1] > 1.2:
                groups.append([o])
            else:
                groups[-1].append(o)
        out_cb: list[tuple[float, float, float, float]] = []
        for g in groups[:2]:
            off_m = float(np.mean(g)) * norm
            out_cb.append((fa_c, m * fa_c + c + off_m, fb_c, m * fb_c + c + off_m))
            for xs_p, ys_p in zip(x_s, m * x_s + c + off_m):
                xi_p, yi_p = int(round(xs_p)), int(round(ys_p))
                if 0 <= yi_p < H and 0 <= xi_p < W:
                    rem_mask[max(0, yi_p - 2) : min(H, yi_p + 3), max(0, xi_p - 2) : min(W, xi_p + 3)] = False
        return out_cb

    cb_found_total = 0
    for fa, fb in flights:
        cbs = _fit_cut_breaks(fa, fb)
        if cbs:
            lines_out.extend(cbs)
            cb_found_total += len(cbs)
        else:
            # Check sub-spans split at walk_x (catches Z-notched diagonal cut-breaks)
            sub_spans = []
            w_in = [wx for wx in walk_xs if fa + 16.0 <= wx <= fb - 16.0]
            if w_in:
                wx = w_in[0]
                sub_spans = [(fa, wx - 1.0), (wx + 1.0, fb)]
            for s0, s1 in sub_spans:
                cbs_sub = _fit_cut_breaks(s0, s1)
                if cbs_sub:
                    lines_out.extend(cbs_sub)
                    cb_found_total += len(cbs_sub)
    if cb_found_total == 0 and len(flights) > 1:
        # Full-width shallow diagonal cut-break spanning both flights (e.g. across handrail gap)
        lines_out.extend(_fit_cut_breaks(x_wL, x_wR))

    if len(lines_out) < 6:
        return None
    inner_box = (float(x_wL + 1.5), float(max(2.0, ty0 - 2.0)), float(x_wR - 1.5), float(min(H - 3.0, ty1 + 2.0)))
    return lines_out, inner_box


def propose_stairs(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    tmask: np.ndarray | None,
) -> list[Proposal]:
    """Reconstruct stairwells via 1D regular tread projection + handrail + RANSAC cut-break."""
    H, W = gray.shape[:2]
    tmask_b = np.zeros((H, W), dtype=bool) if tmask is None else (tmask > 0)
    dom_ang = _dominant_angle_deg(prims)
    is_rotated = abs(dom_ang) >= 3.0
    roi_boxes = _merge_stair_boxes(prims, pad=24.0)
    if not roi_boxes:
        return []

    props: list[Proposal] = []
    for bx0, by0, bx1, by1 in roi_boxes:
        pad = 26 if is_rotated else 20
        rx0 = max(0, int(math.floor(bx0)) - pad)
        ry0 = max(0, int(math.floor(by0)) - pad)
        rx1 = min(W, int(math.ceil(bx1)) + pad)
        ry1 = min(H, int(math.ceil(by1)) + pad)
        cw, ch = rx1 - rx0, ry1 - ry0
        if cw < 45 or ch < 45:
            continue

        crop_g = gray[ry0:ry1, rx0:rx1]
        crop_t = tmask_b[ry0:ry1, rx0:rx1]
        if is_rotated:
            center = (cw * 0.5, ch * 0.5)
            M = cv2.getRotationMatrix2D(center, dom_ang, 1.0)
            g_rot = cv2.warpAffine(crop_g, M, (cw, ch), flags=cv2.INTER_CUBIC, borderValue=255)
            t_rot = cv2.warpAffine(crop_t.astype(np.uint8), M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            M_inv = cv2.invertAffineTransform(M)
        else:
            g_rot = crop_g
            t_rot = crop_t
            M_inv = None

        # Try canonical horizontal treads first, then transposed (vertical treads)
        res_h = _extract_canonical_stair(g_rot, t_rot)
        res_v = _extract_canonical_stair(g_rot.T, t_rot.T)

        chosen = None
        transposed = False
        if res_h is not None and (res_v is None or len(res_h[0]) >= len(res_v[0])):
            chosen = res_h
            transposed = False
        elif res_v is not None:
            chosen = res_v
            transposed = True
        if chosen is None:
            continue

        canon_lines, inner_c = chosen

        def to_global(lx: float, ly: float) -> tuple[float, float]:
            px, py = (ly, lx) if transposed else (lx, ly)
            if M_inv is not None:
                gx = M_inv[0, 0] * px + M_inv[0, 1] * py + M_inv[0, 2]
                gy = M_inv[1, 0] * px + M_inv[1, 1] * py + M_inv[1, 2]
                return rx0 + float(gx), ry0 + float(gy)
            return rx0 + float(px), ry0 + float(py)

        new_prims: list[dict[str, Any]] = []
        for x1, y1, x2, y2 in canon_lines:
            gx1, gy1 = to_global(x1, y1)
            gx2, gy2 = to_global(x2, y2)
            p_new = line((gx1, gy1), (gx2, gy2), "stairs")
            if p_new["length"] >= 3.0 and supported(ink, [p_new], 0.72):
                new_prims.append(p_new)
        if len(new_prims) < 6:
            continue

        # Build safe removal list: ONLY `stairs` or unlabeled `""` lines inside inner stairwell
        # Check bbox corners in global coordinates
        corners = [
            to_global(inner_c[0], inner_c[1]),
            to_global(inner_c[2], inner_c[1]),
            to_global(inner_c[2], inner_c[3]),
            to_global(inner_c[0], inner_c[3]),
        ]
        # Expand removal box to encompass all newly emitted stair primitives + stairwell interior
        all_pts_x = [c[0] for c in corners] + [p["x1"] for p in new_prims] + [p["x2"] for p in new_prims]
        all_pts_y = [c[1] for c in corners] + [p["y1"] for p in new_prims] + [p["y2"] for p in new_prims]
        gx_min, gx_max = min(all_pts_x), max(all_pts_x)
        gy_min, gy_max = min(all_pts_y), max(all_pts_y)
        inner_box = (gx_min, gy_min, gx_max, gy_max)
        max_stair_len = max(gx_max - gx_min, gy_max - gy_min) * 1.15

        # Do NOT delete vertical outer stairwell walls (x_wL / x_wR) since canon_lines doesn't emit them
        wL0 = to_global(inner_c[0] - 1.5, 0.5 * (inner_c[1] + inner_c[3]))
        wR0 = to_global(inner_c[2] + 1.5, 0.5 * (inner_c[1] + inner_c[3]))
        wall_dir = np.array([math.cos(math.radians(dom_ang + (0.0 if transposed else 90.0))),
                             math.sin(math.radians(dom_ang + (0.0 if transposed else 90.0)))])

        rem_ids: list[int] = []
        for p in within(prims, inner_box, pad=4):
            if p["type"] != "line":
                continue
            ps = (p.get("semantic") or "").strip()
            if ps not in ("stairs", ""):
                continue
            plen = float(p.get("length", 0.0))
            if plen > max_stair_len:
                continue
            if plen >= 18.0:
                dx = p["x2"] - p["x1"]
                dy = p["y2"] - p["y1"]
                if abs(dx * wall_dir[0] + dy * wall_dir[1]) / max(1e-6, plen) > 0.96:
                    mx = 0.5 * (p["x1"] + p["x2"])
                    my = 0.5 * (p["y1"] + p["y2"])
                    d_wL = abs((mx - wL0[0]) * (-wall_dir[1]) + (my - wL0[1]) * wall_dir[0])
                    d_wR = abs((mx - wR0[0]) * (-wall_dir[1]) + (my - wR0[1]) * wall_dir[0])
                    if min(d_wL, d_wR) <= 2.5:
                        continue
            rem_ids.append(p["id"])

        # Local 2px rendered geometry check inside stair box to prevent hurting Rendered Geo F1
        bx_i0, by_i0 = max(0, int(gx_min) - 4), max(0, int(gy_min) - 4)
        bx_i1, by_i1 = min(W, int(gx_max) + 5), min(H, int(gy_max) + 5)
        lw, lh = bx_i1 - bx_i0, by_i1 - by_i0
        if lw < 15 or lh < 15:
            continue
        gt_local = (gray[by_i0:by_i1, bx_i0:bx_i1] < 185) & (~tmask_b[by_i0:by_i1, bx_i0:bx_i1])
        if int(gt_local.sum()) < 40:
            continue
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        gt_d = cv2.dilate(gt_local.astype(np.uint8), k2) > 0

        def _local_f1(plist: list[dict[str, Any]]) -> float:
            canvas = np.zeros((lh, lw), dtype=np.uint8)
            for q in plist:
                if q["type"] == "line":
                    cv2.line(
                        canvas,
                        (round(q["x1"] - bx_i0), round(q["y1"] - by_i0)),
                        (round(q["x2"] - bx_i0), round(q["y2"] - by_i0)),
                        1,
                        2,
                    )
            pred = canvas > 0
            if not pred.any():
                return 0.0
            pred_d = cv2.dilate(canvas, k2) > 0
            rec = float((gt_local & pred_d).sum()) / float(gt_local.sum())
            prec = float((pred & gt_d).sum()) / float(pred.sum())
            return 2.0 * rec * prec / max(1e-9, rec + prec)

        old_local = [prims[i] for i in rem_ids]
        f1_old = _local_f1(old_local)
        f1_new = _local_f1(new_prims)
        if f1_new + 0.015 < f1_old:
            continue

        prop = Proposal("stair_1d", inner_box, new_prims, rem_ids)
        if valid_patch(ink, prims, prop):
            props.append(prop)

    return props
