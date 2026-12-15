"""General CAD Swing-Door Enhancer & Hollow-Panel Reconstructor (P1).

100% general, zero-training CAD door post-processor:
1. Orphan Door Leaf Recovery (`_recover_orphan_door_leaves`):
   Finds swing-door arcs lacking a paired leaf line, relabels matching unlabeled
   radial lines when present, or traces ink-verified radial door leaves.
2. Hollow Double-Line Door Leaf Enhancement (`_refine_hollow_door_leaves`):
   Using drawing-wide door cross-section consensus (median leaf thickness >= 2.6px
   and >= 60% wide leaves), splits collapsed centerlines or completes partial twin
   edges into clean 4-line hollow leaf rectangles (2 long sides + 2 end caps),
   while leaving thin-line architectural plans untouched.
3. Matched-Filter Quarter-Arc Detector + Huber Gauss-Newton Refiner (`_detect_missed_doors`):
   On grid/text-peeled ink, detects missed swing doors at inferred door radii,
   refines center/radius via Huber Gauss-Newton, rejects full circles, and verifies
   raw ink leaf legs before emitting.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from cad_blocks import Proposal, arc, line, supported, valid_patch, within
from consensus_blocks import _build_grid_peeled_ink


def _arc_radial_rays(a: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return `(center, u_start, u_end)` unit radial vectors from hinge to arc endpoints."""
    cx, cy = float(a["cx"]), float(a["cy"])
    sx, sy = float(a["sx"]), float(a["sy"])
    ex, ey = float(a["ex"]), float(a["ey"])
    ds = max(1e-6, math.hypot(sx - cx, sy - cy))
    de = max(1e-6, math.hypot(ex - cx, ey - cy))
    return (cx, cy), ((sx - cx) / ds, (sy - cy) / ds), ((ex - cx) / de, (ey - cy) / de)


def _match_leaf_for_arc(a: dict[str, Any], lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return existing door leaf lines belonging to swing-door arc `a`."""
    cx, cy, r = float(a["cx"]), float(a["cy"]), float(a["r"])
    sx, sy = float(a["sx"]), float(a["sy"])
    ex, ey = float(a["ex"]), float(a["ey"])
    matched: list[dict[str, Any]] = []
    for l in lines:
        L = float(l.get("length", 0.0))
        if L < max(12.0, 0.45 * r) or L > 1.65 * r + 10.0:
            continue
        p1 = (float(l["x1"]), float(l["y1"]))
        p2 = (float(l["x2"]), float(l["y2"]))
        d1_c = math.hypot(p1[0] - cx, p1[1] - cy)
        d2_c = math.hypot(p2[0] - cx, p2[1] - cy)
        d_hinge = min(d1_c, d2_c)
        d_far = max(d1_c, d2_c)
        tip = p2 if d1_c <= d2_c else p1
        d_tip = min(math.hypot(tip[0] - sx, tip[1] - sy), math.hypot(tip[0] - ex, tip[1] - ey))
        # Match either via hinge+radius OR via tip touching arc endpoint + hinge proximity
        cond_hinge = d_hinge <= max(8.5, 0.28 * r) and (0.58 * r - 4.0) <= d_far <= (1.35 * r + 6.0)
        cond_tip = d_tip <= max(8.5, 0.16 * r) and d_hinge <= max(16.0, 0.35 * r)
        if cond_hinge or cond_tip:
            matched.append(l)
    return matched


def _sample_transverse_width(gray: np.ndarray, l: dict[str, Any]) -> tuple[float, float, float]:
    """Sample 9-station median transverse profile of line `l`.

    Returns `(dark_width_px, left_edge_offset, right_edge_offset)`.
    """
    H, W = gray.shape[:2]
    L = float(l.get("length", 0.0))
    if L < 14.0:
        return 0.0, -0.75, 0.75
    ux = (float(l["x2"]) - float(l["x1"])) / L
    uy = (float(l["y2"]) - float(l["y1"])) / L
    nx, ny = -uy, ux
    offs = np.linspace(-5.5, 5.5, 45)  # 0.25 px step
    ts = np.linspace(0.22, 0.78, 9)
    pxs = float(l["x1"]) + ts[:, None] * (float(l["x2"]) - float(l["x1"])) + offs[None, :] * nx
    pys = float(l["y1"]) + ts[:, None] * (float(l["y2"]) - float(l["y1"])) + offs[None, :] * ny
    xs = np.clip(pxs, 0.0, float(W - 1)).astype(np.float32)
    ys = np.clip(pys, 0.0, float(H - 1)).astype(np.float32)
    vals = cv2.remap(gray.astype(np.float32), xs, ys, cv2.INTER_LINEAR)
    med = np.median(vals, axis=0)

    # Central contiguous dark plateau (or adjacent edges) around index 22 (offset 0.0)
    dark = med < 165.0
    if not dark[18:27].any():
        return 0.0, -0.75, 0.75
    # Grow contiguous dark span (allowing 1.5px interior white center gap inside hollow panel)
    c_idx = int(18 + np.argmin(med[18:27]))
    lo = hi = c_idx
    gap = 0
    for i in range(c_idx - 1, -1, -1):
        if dark[i]:
            lo = i
            gap = 0
        else:
            gap += 1
            if gap > 6:
                break
    gap = 0
    for i in range(c_idx + 1, len(dark)):
        if dark[i]:
            hi = i
            gap = 0
        else:
            gap += 1
            if gap > 6:
                break
    w_px = float((hi - lo) * 0.25)
    # Locate outer line centers inside left half [lo..mid] and right half [mid..hi]
    mid = (lo + hi) // 2
    sub_l = med[lo : mid + 1]
    sub_r = med[mid : hi + 1]
    o_l = float(offs[lo + int(np.argmin(sub_l))]) if len(sub_l) else float(offs[lo])
    o_r = float(offs[mid + int(np.argmin(sub_r))]) if len(sub_r) else float(offs[hi])
    if w_px >= 2.6 and (o_r - o_l) < 1.6:
        o_l = float(offs[lo]) + 0.70
        o_r = float(offs[hi]) - 0.70
    return w_px, o_l, o_r


def _ray_ink_and_flank(gray: np.ndarray, cx: float, cy: float, ux: float, uy: float, r: float) -> tuple[float, float, float]:
    """Measure best lateral offset in [-2.5..+2.5]px, radial ink support, and white flank clearance."""
    H, W = gray.shape[:2]
    nx, ny = -uy, ux
    ts = np.linspace(4.0, max(5.0, r - 2.0), max(12, int(round(r))))
    best_score = -1.0
    best_off = 0.0
    best_ink = 0.0
    best_flank = 0.0
    for off in np.linspace(-2.5, 2.5, 11):
        xs = np.clip(np.round(cx + off * nx + ts * ux).astype(int), 0, W - 1)
        ys = np.clip(np.round(cy + off * ny + ts * uy).astype(int), 0, H - 1)
        ink_cov = float((gray[ys, xs] < 170).mean())
        # Check bilateral white corridors at +/-4.5px (only middle [0.25..0.85]*r)
        ts_m = ts[len(ts) // 5 : (4 * len(ts)) // 5]
        fl_vals = []
        for sgn in (-4.5, 4.5):
            fx = np.clip(np.round(cx + (off + sgn) * nx + ts_m * ux).astype(int), 0, W - 1)
            fy = np.clip(np.round(cy + (off + sgn) * ny + ts_m * uy).astype(int), 0, H - 1)
            fl_vals.append(float((gray[fy, fx] > 205).mean()))
        flank_clr = 0.5 * (fl_vals[0] + fl_vals[1])
        sc = ink_cov + 0.35 * max(fl_vals)
        if ink_cov >= 0.65 and sc > best_score:
            best_score = sc
            best_off = float(off)
            best_ink = ink_cov
            best_flank = flank_clr
    return best_off, best_ink, best_flank


def _has_collinear_non_door(prims: list[dict[str, Any]], ax: float, ay: float, bx: float, by: float) -> bool:
    """Return True if an existing non-door line overlaps segment (ax,ay)->(bx,by) closely."""
    L = math.hypot(bx - ax, by - ay)
    if L < 6.0:
        return False
    ux, uy = (bx - ax) / L, (by - ay) / L
    mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
    for p in prims:
        if p.get("deleted") or p["type"] != "line":
            continue
        ps = (p.get("semantic") or "").strip()
        if ps in ("single_leaf_door", "double_leaf_door"):
            continue
        pl = float(p.get("length", 0.0))
        if pl < 12.0:
            continue
        px1, py1, px2, py2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
        vx, vy = (px2 - px1) / pl, (py2 - py1) / pl
        if abs(ux * vx + uy * vy) < 0.94:
            continue
        d_perp = abs((mx - px1) * (-vy) + (my - py1) * vx)
        if d_perp <= 3.5:
            t1 = (px1 - ax) * ux + (py1 - ay) * uy
            t2 = (px2 - ax) * ux + (py2 - ay) * uy
            ov = min(L, max(t1, t2)) - max(0.0, min(t1, t2))
            if ov >= 0.45 * min(L, pl):
                return True
    return False


def _recover_orphan_door_leaves(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
) -> list[Proposal]:
    """Relabel or trace radial leaves for existing door arcs lacking a leaf line."""
    door_arcs = [
        p
        for p in prims
        if not p.get("deleted")
        and p["type"] == "arc"
        and p.get("semantic") in ("single_leaf_door", "double_leaf_door")
        and float(p.get("r", 0.0)) >= 15.0
    ]
    door_lines = [
        p
        for p in prims
        if not p.get("deleted")
        and p["type"] == "line"
        and p.get("semantic") in ("single_leaf_door", "double_leaf_door")
    ]
    unlabeled_lines = [
        p
        for p in prims
        if not p.get("deleted") and p["type"] == "line" and (p.get("semantic") or "") == "" and float(p.get("length", 0.0)) >= 14.0
    ]

    props: list[Proposal] = []
    used_unlabeled: set[int] = set()
    for a in door_arcs:
        if _match_leaf_for_arc(a, door_lines):
            continue
        sem = str(a["semantic"])
        cx, cy, r = float(a["cx"]), float(a["cy"]), float(a["r"])
        sx, sy = float(a["sx"]), float(a["sy"])
        ex, ey = float(a["ex"]), float(a["ey"])

        # Step 1: Check unlabeled line ending near S or E and heading toward hinge C
        best_u = None
        best_ud = 999.0
        for u in unlabeled_lines:
            if u["id"] in used_unlabeled:
                continue
            ul = float(u["length"])
            if ul < 0.55 * r or ul > 1.45 * r + 10.0:
                continue
            p1, p2 = (float(u["x1"]), float(u["y1"])), (float(u["x2"]), float(u["y2"]))
            for tip in ((sx, sy), (ex, ey)):
                dt1 = math.hypot(p1[0] - tip[0], p1[1] - tip[1])
                dt2 = math.hypot(p2[0] - tip[0], p2[1] - tip[1])
                if dt1 <= dt2:
                    d_tip, other = dt1, p2
                else:
                    d_tip, other = dt2, p1
                d_h = math.hypot(other[0] - cx, other[1] - cy)
                if d_tip <= max(7.5, 0.16 * r) and d_h <= max(18.0, 0.36 * r):
                    score_d = d_tip + 0.5 * d_h
                    if score_d < best_ud:
                        best_ud = score_d
                        best_u = u
        if best_u is not None:
            used_unlabeled.add(best_u["id"])
            box = (min(cx, best_u["x1"], best_u["x2"]), min(cy, best_u["y1"], best_u["y2"]),
                   max(cx, best_u["x1"], best_u["x2"]), max(cy, best_u["y1"], best_u["y2"]))
            props.append(Proposal("door_orphan_label", box, labels={best_u["id"]: sem}))
            door_lines.append({**best_u, "semantic": sem})
            continue

        # Step 2: Trace radial leaf directly from gray along u_S or u_E
        _, u_s, u_e = _arc_radial_rays(a)
        best_cand = None
        best_score = -1.0
        for ux, uy in (u_s, u_e):
            off, ink_cov, flank_clr = _ray_ink_and_flank(gray, cx, cy, ux, uy, r)
            if ink_cov < 0.75 or flank_clr < 0.45:
                continue
            nx, ny = -uy, ux
            ax, ay = cx + off * nx, cy + off * ny
            bx, by = ax + r * ux, ay + r * uy
            if _has_collinear_non_door(prims, ax, ay, bx, by):
                continue
            sc = ink_cov + 0.5 * flank_clr
            if sc > best_score:
                best_score = sc
                best_cand = (ax, ay, bx, by)
        if best_cand is not None:
            ax, ay, bx, by = best_cand
            nl = line((ax, ay), (bx, by), sem)
            if supported(ink, [nl], 0.78):
                box = (min(ax, bx) - 2.0, min(ay, by) - 2.0, max(ax, bx) + 2.0, max(ay, by) + 2.0)
                props.append(Proposal("door_orphan_trace", box, add=[nl]))
                door_lines.append(nl)
    return props


def _refine_hollow_door_leaves(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
) -> list[Proposal]:
    """For hollow-panel drawings (consensus median leaf width >= 2.6px), emit 4-line door leaves."""
    door_arcs = [
        p
        for p in prims
        if not p.get("deleted")
        and p["type"] == "arc"
        and p.get("semantic") in ("single_leaf_door", "double_leaf_door")
        and float(p.get("r", 0.0)) >= 15.0
    ]
    door_lines = [
        p
        for p in prims
        if not p.get("deleted")
        and p["type"] == "line"
        and p.get("semantic") in ("single_leaf_door", "double_leaf_door")
    ]
    if len(door_arcs) < 3 or len(door_lines) < 3:
        return []

    widths: list[float] = []
    for l in door_lines:
        if float(l.get("length", 0.0)) < 16.0:
            continue
        w_px, _, _ = _sample_transverse_width(gray, l)
        if w_px > 0.0:
            widths.append(w_px)
    if len(widths) < 4:
        return []
    med_w = float(np.median(widths))
    frac_wide = float(np.mean([w >= 2.5 for w in widths]))
    if not (med_w >= 2.6 and frac_wide >= 0.60):
        return []

    H, W = gray.shape[:2]
    props: list[Proposal] = []
    consumed_line_ids: set[int] = set()

    for a in door_arcs:
        sem = str(a["semantic"])
        matched = [l for l in _match_leaf_for_arc(a, door_lines) if l["id"] not in consumed_line_ids]
        long_matched = [l for l in matched if float(l.get("length", 0.0)) >= max(16.0, 0.55 * float(a["r"]))]
        if not long_matched:
            continue
        # Primary leaf vector anchored from hinge side to tip side
        ref = max(long_matched, key=lambda l: float(l.get("length", 0.0)))
        cx, cy = float(a["cx"]), float(a["cy"])
        p1, p2 = (float(ref["x1"]), float(ref["y1"])), (float(ref["x2"]), float(ref["y2"]))
        if math.hypot(p1[0] - cx, p1[1] - cy) > math.hypot(p2[0] - cx, p2[1] - cy):
            p1, p2 = p2, p1
        L = max(1e-6, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        ux, uy = (p2[0] - p1[0]) / L, (p2[1] - p1[1]) / L
        nx, ny = -uy, ux

        w_px, o_l, o_r = _sample_transverse_width(gray, ref)
        if w_px < 2.2 or abs(o_r - o_l) < 1.6 or abs(o_r - o_l) > 6.5:
            if len(long_matched) >= 2:
                mx_r = 0.5 * (p1[0] + p2[0])
                my_r = 0.5 * (p1[1] + p2[1])
                ds = []
                for m in long_matched:
                    mx_m = 0.5 * (float(m["x1"]) + float(m["x2"]))
                    my_m = 0.5 * (float(m["y1"]) + float(m["y2"]))
                    ds.append((mx_m - mx_r) * nx + (my_m - my_r) * ny)
                o_l, o_r = min(ds), max(ds)
                if o_r - o_l < 1.6 or o_r - o_l > 6.5:
                    continue
            else:
                continue

        # Refine exact longitudinal extent [t0..t1] inside [-4 .. L+4]
        ts_scan = np.linspace(-4.0, L + 4.0, int(round(L + 8.0)) + 1)
        band_offs = np.linspace(o_l - 0.5, o_r + 0.5, 5)
        xs_s = np.clip(p1[0] + ts_scan[:, None] * ux + band_offs[None, :] * nx, 0.0, float(W - 1)).astype(np.float32)
        ys_s = np.clip(p1[1] + ts_scan[:, None] * uy + band_offs[None, :] * ny, 0.0, float(H - 1)).astype(np.float32)
        grid_v = cv2.remap(gray.astype(np.float32), xs_s, ys_s, cv2.INTER_LINEAR)
        row_dark = (grid_v < 165.0).mean(axis=1) >= 0.40
        idx_on = np.where(row_dark)[0]
        if len(idx_on) < 12:
            continue
        t0 = float(ts_scan[idx_on[0]])
        t1 = float(ts_scan[idx_on[-1]])
        if t1 - t0 < max(14.0, 0.50 * float(a["r"])):
            continue

        c00 = (p1[0] + t0 * ux + o_l * nx, p1[1] + t0 * uy + o_l * ny)
        c10 = (p1[0] + t1 * ux + o_l * nx, p1[1] + t1 * uy + o_l * ny)
        c01 = (p1[0] + t0 * ux + o_r * nx, p1[1] + t0 * uy + o_r * ny)
        c11 = (p1[0] + t1 * ux + o_r * nx, p1[1] + t1 * uy + o_r * ny)

        l_s1 = line(c00, c10, sem)
        l_s2 = line(c01, c11, sem)
        if not (supported(ink, [l_s1], 0.72) and supported(ink, [l_s2], 0.72)):
            continue
        new_prims = [l_s1, l_s2]
        # Base & tip end caps
        for ca, cb in ((c00, c01), (c10, c11)):
            cap = line(ca, cb, sem)
            if supported(ink, [cap], 0.68):
                new_prims.append(cap)

        # Collect ALL door lines (long + short caps) strictly inside/overlapping this hollow leaf rectangle
        box_pts = [c00, c10, c01, c11]
        bx0 = min(pt[0] for pt in box_pts) - 2.5
        by0 = min(pt[1] for pt in box_pts) - 2.5
        bx1 = max(pt[0] for pt in box_pts) + 2.5
        by1 = max(pt[1] for pt in box_pts) + 2.5
        rem_ids: list[int] = []
        for dl in door_lines:
            if dl["id"] in consumed_line_ids or "id" not in dl:
                continue
            dlen = float(dl.get("length", 0.0))
            if dlen > L + 8.0:
                continue
            dmx = 0.5 * (float(dl["x1"]) + float(dl["x2"]))
            dmy = 0.5 * (float(dl["y1"]) + float(dl["y2"]))
            t_m = (dmx - p1[0]) * ux + (dmy - p1[1]) * uy
            n_m = (dmx - p1[0]) * nx + (dmy - p1[1]) * ny
            if t0 - 3.0 <= t_m <= t1 + 3.0 and o_l - 2.5 <= n_m <= o_r + 2.5:
                # Verify orientation aligns longitudinally OR matches end cap
                dl_dx = (float(dl["x2"]) - float(dl["x1"])) / max(1e-6, dlen)
                dl_dy = (float(dl["y2"]) - float(dl["y1"])) / max(1e-6, dlen)
                cos_l = abs(dl_dx * ux + dl_dy * uy)
                if cos_l >= 0.90 or (dlen <= 8.5 and abs(dl_dx * nx + dl_dy * ny) >= 0.85):
                    rem_ids.append(dl["id"])
                    consumed_line_ids.add(dl["id"])

        if not rem_ids and len(new_prims) <= len(long_matched):
            continue
        props.append(Proposal("door_hollow_leaf", (bx0, by0, bx1, by1), add=new_prims, remove=rem_ids))
    return props


def _refine_arc_gn(gray: np.ndarray, cx0: float, cy0: float, r0: float, q_ang0: float, q_ang1: float) -> tuple[float, float, float, float]:
    """Refine `(cx, cy, r)` over quarter-arc `[q_ang0, q_ang1]` using Huber IRLS (6 iters)."""
    H, W = gray.shape[:2]
    thetas = np.linspace(q_ang0, q_ang1, 24)
    ct, st = np.cos(thetas), np.sin(thetas)
    cx, cy, r = cx0, cy0, r0
    for _ in range(6):
        pts_x: list[float] = []
        pts_y: list[float] = []
        for t in range(len(thetas)):
            # Sample best dark point along normal in [-3..+3]px
            best_v = 255.0
            best_r = r
            for dr in (-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5):
                xi = int(round(cx + (r + dr) * ct[t]))
                yi = int(round(cy + (r + dr) * st[t]))
                if 0 <= xi < W and 0 <= yi < H:
                    v = float(gray[yi, xi])
                    if v < best_v:
                        best_v = v
                        best_r = r + dr
            if best_v < 165.0:
                pts_x.append(cx + best_r * ct[t])
                pts_y.append(cy + best_r * st[t])
        if len(pts_x) < 10:
            break
        px = np.asarray(pts_x, dtype=np.float64)
        py = np.asarray(pts_y, dtype=np.float64)
        dx, dy = px - cx, py - cy
        di = np.maximum(1e-6, np.hypot(dx, dy))
        res = di - r
        huber_w = np.minimum(1.0, 1.2 / np.maximum(1e-3, np.abs(res)))
        J = np.column_stack([-dx / di, -dy / di, -np.ones_like(di)])
        Jw = J * huber_w[:, None]
        H_mat = Jw.T @ J + 1e-4 * np.eye(3)
        g_vec = -(Jw.T @ res)
        delta = np.linalg.solve(H_mat, g_vec)
        if float(np.linalg.norm(delta)) > 4.0:
            delta *= 4.0 / float(np.linalg.norm(delta))
        cx += float(delta[0])
        cy += float(delta[1])
        r += float(delta[2])
        if float(np.linalg.norm(delta)) < 0.05:
            break

    # Final arc ink fraction over trimmed interior 90%
    th_check = np.linspace(q_ang0 + 0.05 * (q_ang1 - q_ang0), q_ang1 - 0.05 * (q_ang1 - q_ang0), 28)
    xs = np.clip(np.round(cx + r * np.cos(th_check)).astype(int), 0, W - 1)
    ys = np.clip(np.round(cy + r * np.sin(th_check)).astype(int), 0, H - 1)
    arc_cov = float((gray[ys, xs] < 170).mean())
    return cx, cy, r, arc_cov


def _detect_missed_doors(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    tmask: np.ndarray | None,
) -> list[Proposal]:
    """Detect missed swing doors via downsampled quarter-arc matched filter + Gauss-Newton."""
    H, W = gray.shape[:2]
    clean = _build_grid_peeled_ink(gray, tmask, prims)
    # Build binary residual ink map excluding existing covered primitives (lines/arcs/circles)
    cov = np.zeros((H, W), dtype=np.uint8)
    existing_arcs: list[tuple[float, float, float]] = []
    door_radii: list[float] = []
    for p in prims:
        if p.get("deleted"):
            continue
        if p["type"] == "line":
            cv2.line(cov, (round(p["x1"]), round(p["y1"])), (round(p["x2"]), round(p["y2"])), 1, 3)
        elif p["type"] == "circle":
            existing_arcs.append((float(p["cx"]), float(p["cy"]), float(p["r"])))
            cv2.circle(cov, (round(p["cx"]), round(p["cy"])), round(p["r"]), 1, 3)
        elif p["type"] == "arc":
            existing_arcs.append((float(p["cx"]), float(p["cy"]), float(p["r"])))
            if p.get("semantic") in ("single_leaf_door", "double_leaf_door"):
                door_radii.append(float(p["r"]))
            pts = np.array(
                [
                    [
                        round(float(p["cx"]) + float(p["r"]) * math.cos(t)),
                        round(float(p["cy"]) + float(p["r"]) * math.sin(t)),
                    ]
                    for t in np.linspace(math.radians(float(p.get("a0", 0.0))), math.radians(float(p.get("a1", 90.0))), 20)
                ],
                dtype=np.int32,
            )
            if len(pts) >= 2:
                cv2.polylines(cov, [pts], False, 1, 3)

    if len(door_radii) < 2:
        # Never fire DoG swing-door synthesis on drawings without existing doors (e.g. elevations/sections)
        return []
    door_radii.sort()
    r_cands: list[float] = []
    for rv in door_radii:
        if 16.0 <= rv <= 58.0 and all(abs(rv - rc) >= 5.0 for rc in r_cands):
            r_cands.append(round(rv, 1))
    if not r_cands:
        return []

    res_ink = ((clean < 175) & (cov == 0)).astype(np.float32)
    # 2x downsample for ultra-fast filter2D scan
    s = 2
    res_ds = cv2.resize(res_ink, (W // s, H // s), interpolation=cv2.INTER_AREA)
    # Also compute full ink at 2x downsample for verification without cov blanking
    full_ds = ((cv2.resize((clean < 175).astype(np.float32), (W // s, H // s), interpolation=cv2.INTER_AREA)) > 0.15).astype(np.float32)

    # Estimate dominant orientation for tilted drawings (e.g. 15-deg rotated plans)
    dom_rad = 0.0
    hist = np.zeros(90, dtype=np.float64)
    for p in prims:
        if not p.get("deleted") and p["type"] == "line" and float(p.get("length", 0.0)) >= 60.0:
            ang = math.degrees(math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"])) % 90.0
            hist[int(round(ang)) % 90] += float(p["length"])
    if hist.max() > 0:
        b = float(np.argmax(hist))
        dom_rad = math.radians(b - 90.0 if b > 45.0 else b)

    quad_offsets = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]
    candidates: list[tuple[float, float, float, float, float, float]] = []

    for rc in r_cands:
        rds = rc / float(s)
        ksize = int(math.ceil(rds)) * 2 + 5
        kr = ksize // 2
        for qo in quad_offsets:
            q0 = dom_rad + qo
            q1 = q0 + 0.5 * math.pi
            kern = np.zeros((ksize, ksize), dtype=np.float32)
            # Only interior [8%..92%] of quarter arc to avoid wall endpoints
            thetas = np.linspace(q0 + 0.08 * 0.5 * math.pi, q1 - 0.08 * 0.5 * math.pi, 22)
            pts_k = {(int(round(kr + rds * math.cos(t))), int(round(kr + rds * math.sin(t)))) for t in thetas}
            for xk, yk in pts_k:
                if 0 <= xk < ksize and 0 <= yk < ksize:
                    kern[yk, xk] = 1.0
            n_k = float(kern.sum())
            if n_k < 8.0:
                continue
            kern /= n_k
            # Match residual ink map, require strong uncovered quarter arc
            resp_res = cv2.filter2D(res_ds, -1, kern, borderType=cv2.BORDER_CONSTANT)
            resp_full = cv2.filter2D(full_ds, -1, kern, borderType=cv2.BORDER_CONSTANT)
            hits = np.argwhere((resp_res >= 0.42) & (resp_full >= 0.65))
            if len(hits) == 0:
                continue
            # Sort descending by response and local-NMS within 10px
            vals = resp_full[hits[:, 0], hits[:, 1]]
            order = np.argsort(-vals)
            for idx in order[:40]:
                yi, xi = int(hits[idx, 0]), int(hits[idx, 1])
                cx0, cy0 = (xi + 0.5) * s, (yi + 0.5) * s
                # Reject if near existing arc or circle center
                if any(math.hypot(cx0 - ax, cy0 - ay) < 16.0 and abs(rc - ar) < 10.0 for ax, ay, ar in existing_arcs):
                    continue
                if any(math.hypot(cx0 - c[1], cy0 - c[2]) < 14.0 for c in candidates):
                    continue
                candidates.append((float(vals[idx]), cx0, cy0, rc, q0, q1))

    props: list[Proposal] = []
    accepted: list[tuple[float, float, float]] = []
    candidates.sort(key=lambda z: -z[0])
    for _, cx0, cy0, rc, q0, q1 in candidates:
        if any(math.hypot(cx0 - ax, cy0 - ay) < 14.0 for ax, ay, _ in accepted):
            continue
        cx, cy, r, arc_cov = _refine_arc_gn(clean, cx0, cy0, rc, q0, q1)
        if not (16.0 <= r <= 58.0) or arc_cov < 0.80:
            continue
        if any(math.hypot(cx - ax, cy - ay) < 16.0 and abs(r - ar) < 10.0 for ax, ay, ar in existing_arcs):
            continue

        # Reject full circles (check opposite 270 deg)
        opp_thetas = np.linspace(q1 + 0.15, q0 + 2.0 * math.pi - 0.15, 36)
        ox = np.clip(np.round(cx + r * np.cos(opp_thetas)).astype(int), 0, W - 1)
        oy = np.clip(np.round(cy + r * np.sin(opp_thetas)).astype(int), 0, H - 1)
        if float((clean[oy, ox] < 170).mean()) > 0.30:
            continue

        # Must have a crisp verified leaf leg on ONE radial ray and NOT a wall
        u_q0 = (math.cos(q0), math.sin(q0))
        u_q1 = (math.cos(q1), math.sin(q1))
        chosen_ray = None
        for ux, uy in (u_q0, u_q1):
            off, ink_cov, flank_clr = _ray_ink_and_flank(gray, cx, cy, ux, uy, r)
            if ink_cov >= 0.78 and flank_clr >= 0.55:
                nx, ny = -uy, ux
                ax, ay = cx + off * nx, cy + off * ny
                bx, by = ax + r * ux, ay + r * uy
                if not _has_collinear_non_door(prims, ax, ay, bx, by):
                    chosen_ray = (ax, ay, bx, by)
                    break
        if chosen_ray is None:
            continue

        ax, ay, bx, by = chosen_ray
        a_new = arc((cx, cy), r, q0, 0.5 * math.pi, "single_leaf_door")
        l_new = line((ax, ay), (bx, by), "single_leaf_door")
        if not (supported(ink, [a_new], 0.78) and supported(ink, [l_new], 0.78)):
            continue
        pts_x = [cx, ax, bx, cx + r * math.cos(q0), cx + r * math.cos(q1), cx + r * math.cos(0.5 * (q0 + q1))]
        pts_y = [cy, ay, by, cy + r * math.sin(q0), cy + r * math.sin(q1), cy + r * math.sin(0.5 * (q0 + q1))]
        box = (min(pts_x) - 2.0, min(pts_y) - 2.0, max(pts_x) + 2.0, max(pts_y) + 2.0)
        # Skip if overlaps any non-door block box heavily
        skip = False
        for pw in within(prims, box, pad=0):
            ps = (pw.get("semantic") or "").strip()
            if ps in ("stairs", "toilet", "sink", "bathtub", "squat_toilet", "urinal", "bed", "table", "chair", "sofa"):
                skip = True
                break
        if skip:
            continue
        props.append(Proposal("door_dog_swing", box, add=[a_new, l_new]))
        accepted.append((cx, cy, r))
    return props


def propose_doors(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    tmask: np.ndarray | None,
    *,
    enable_orphans: bool = True,
    enable_hollow: bool = True,
    enable_dog: bool = True,
) -> list[Proposal]:
    """Run P1 swing-door enhancements returning Proposals."""
    props: list[Proposal] = []
    working = list(prims)
    if enable_orphans:
        op = _recover_orphan_door_leaves(gray, ink, working)
        props.extend(op)
    if enable_hollow:
        hp = _refine_hollow_door_leaves(gray, ink, working)
        props.extend(hp)
    if enable_dog:
        dp = _detect_missed_doors(gray, ink, working, tmask)
        props.extend(dp)
    return [p for p in props if valid_patch(ink, prims, p)]
