"""General Axis-Circle Recovery & Tangent-Stub Pruning (P1).

100% general, zero-training circle & tangent cleanup module:
1. `_stitch_and_recover_circles`:
   - Stitches >=2 co-circular non-door unlabeled/annotation arcs into crisp `circle`
     primitives after 360-deg ink verification + outer white-annulus check.
   - Uses a drawing's own recurring standard circle radii (plus grid-peeled hollow
     ring matched filtering) to recover missing medium/axis circles (including circles
     broken by crossing grid lines into arcs or polygon chords), while strictly rejecting
     rectangular pockets / text glyphs via circular outer-annulus white guard.
2. `_prune_axis_circle_tangents`:
   - Identifies short (`< 38px`) unlabeled or annotation lines grazing axis-number circles
     (`8 <= r <= 50px`). Using the raw grayscale image, checks whether removing the
     circle rim (`r +- 2.6px`) leaves ZERO independent dark ink pixels along the line;
     only pure sknw tangent/chord artifacts (outside text masks) are pruned.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from cad_blocks import Proposal, circle, supported, valid_patch, within
from consensus_blocks import _build_grid_peeled_ink


def _refine_circle_gn(gray: np.ndarray, cx0: float, cy0: float, r0: float) -> tuple[float, float, float, float]:
    """Refine full circle `(cx, cy, r)` via 6-iter 360-deg Huber Gauss-Newton on raw gray."""
    H, W = gray.shape[:2]
    thetas = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    cx, cy, r = cx0, cy0, r0
    for _ in range(6):
        pts_x: list[float] = []
        pts_y: list[float] = []
        for t in range(len(thetas)):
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
            if best_v < 168.0:
                pts_x.append(cx + best_r * ct[t])
                pts_y.append(cy + best_r * st[t])
        if len(pts_x) < 18:
            break
        px = np.asarray(pts_x, dtype=np.float64)
        py = np.asarray(pts_y, dtype=np.float64)
        dx, dy = px - cx, py - cy
        di = np.maximum(1e-6, np.hypot(dx, dy))
        res = di - r
        huber_w = np.minimum(1.0, 1.2 / np.maximum(1e-3, np.abs(res)))
        J = np.column_stack([-dx / di, -dy / di, -np.ones_like(di)])
        Jw = J * huber_w[:, None]
        delta = np.linalg.solve(Jw.T @ J + 1e-4 * np.eye(3), -(Jw.T @ res))
        nrm = float(np.linalg.norm(delta))
        if nrm > 3.5:
            delta *= 3.5 / nrm
        cx += float(delta[0])
        cy += float(delta[1])
        r += float(delta[2])
        if nrm < 0.04:
            break

    # 360-deg ink coverage around refined rim
    xs = np.clip(np.round(cx + r * ct).astype(int), 0, W - 1)
    ys = np.clip(np.round(cy + r * st).astype(int), 0, H - 1)
    # 1px radial tolerance
    cov = np.zeros(len(thetas), dtype=bool)
    for dr in (-0.8, 0.0, 0.8):
        xr = np.clip(np.round(cx + (r + dr) * ct).astype(int), 0, W - 1)
        yr = np.clip(np.round(cy + (r + dr) * st).astype(int), 0, H - 1)
        cov |= gray[yr, xr] < 170
    return cx, cy, r, float(cov.mean())


def _passes_circular_annulus_guard(
    gray: np.ndarray,
    tmask_b: np.ndarray,
    cx: float,
    cy: float,
    r: float,
) -> bool:
    """Verify circular outer white annulus (rejects squares/digits) & hollow interior."""
    H, W = gray.shape[:2]
    if r < 10.0 or cx - r - 5 < 0 or cy - r - 5 < 0 or cx + r + 5 >= W or cy + r + 5 >= H:
        return False
    thetas = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)

    # Outer white annulus at [r + 3.2 .. r + 4.8] (allow adjacent wall/grid lines, reject solid blocks)
    outer_clear = np.zeros(len(thetas), dtype=bool)
    for dr in (3.2, 4.4):
        ox = np.clip(np.round(cx + (r + dr) * ct).astype(int), 0, W - 1)
        oy = np.clip(np.round(cy + (r + dr) * st).astype(int), 0, H - 1)
        outer_clear |= (gray[oy, ox] > 192) | tmask_b[oy, ox]
    if float(outer_clear.mean()) < 0.55:
        return False

    # Inner white annulus at ~0.55*r (well inside stroke halo, excluding center tmask)
    r_in = max(3.5, min(r - 3.5, 0.58 * r))
    if r_in >= 3.5:
        ix = np.clip(np.round(cx + r_in * ct).astype(int), 0, W - 1)
        iy = np.clip(np.round(cy + r_in * st).astype(int), 0, H - 1)
        non_text = ~tmask_b[iy, ix]
        if int(non_text.sum()) >= 10:
            if float((gray[iy[non_text], ix[non_text]] > 188).mean()) < 0.65:
                return False

    # Corner-spike check for squares: at +/-45 deg, squares extend to sqrt(2)*r (~1.41*r);
    # ensure ink doesn't form dark square corners at (cx +- r, cy +- r)
    corner_dark = 0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            kx = int(round(cx + sx * 0.96 * r))
            ky = int(round(cy + sy * 0.96 * r))
            if 0 <= kx < W and 0 <= ky < H and gray[ky, kx] < 165 and not tmask_b[ky, kx]:
                corner_dark += 1
    if corner_dark >= 3:
        return False
    return True


def _collect_circle_removals(
    prims: list[dict[str, Any]],
    gray: np.ndarray,
    tmask_b: np.ndarray,
    cx: float,
    cy: float,
    r: float,
) -> list[int]:
    """Collect broken arcs & pure-rim polygon chords consumed by recovered circle `(cx, cy, r)`."""
    H, W = gray.shape[:2]
    rem_ids: list[int] = []
    box = (cx - r - 6.0, cy - r - 6.0, cx + r + 6.0, cy + r + 6.0)
    for p in within(prims, box, pad=2):
        ps = (p.get("semantic") or "").strip()
        if ps not in ("", "annotation"):
            continue
        if p["type"] == "arc":
            dc = math.hypot(float(p["cx"]) - cx, float(p["cy"]) - cy)
            if dc <= max(5.0, 0.20 * r) and abs(float(p["r"]) - r) <= max(4.0, 0.16 * r):
                rem_ids.append(p["id"])
        elif p["type"] == "line":
            pl = float(p.get("length", 0.0))
            if pl > min(34.0, 1.35 * r):
                continue
            p1 = (float(p["x1"]), float(p["y1"]))
            p2 = (float(p["x2"]), float(p["y2"]))
            d1 = math.hypot(p1[0] - cx, p1[1] - cy)
            d2 = math.hypot(p2[0] - cx, p2[1] - cy)
            if max(d1, d2) > r + 4.5 or min(d1, d2) < r - 5.5:
                continue
            mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
            if tmask_b[min(H - 1, max(0, int(round(my)))), min(W - 1, max(0, int(round(mx))))]:
                continue
            # Only remove if segment has <= 1 dark pixel outside rim annulus [r-2.5..r+2.5]
            ts = np.linspace(0.0, 1.0, max(7, int(round(pl)) + 1))
            pxs = np.clip(np.round(p1[0] + ts * (p2[0] - p1[0])).astype(int), 0, W - 1)
            pys = np.clip(np.round(p1[1] + ts * (p2[1] - p1[1])).astype(int), 0, H - 1)
            dists = np.hypot(pxs - cx, pys - cy)
            outside = np.abs(dists - r) > 2.5
            non_rim_dark = int((outside & (gray[pys, pxs] < 170)).sum())
            if non_rim_dark <= 1:
                rem_ids.append(p["id"])
    return rem_ids


def _stitch_and_recover_circles(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    tmask: np.ndarray | None,
) -> list[Proposal]:
    """Recover broken or missing medium/axis circles (`r >= 11px`) safely."""
    H, W = gray.shape[:2]
    tmask_b = np.zeros((H, W), dtype=bool) if tmask is None else (tmask > 0)

    existing_circles = [
        (float(p["cx"]), float(p["cy"]), float(p["r"]))
        for p in prims
        if not p.get("deleted") and p["type"] == "circle" and float(p.get("r", 0.0)) >= 8.0
    ]
    door_arcs = [
        (float(p["cx"]), float(p["cy"]), float(p["r"]))
        for p in prims
        if not p.get("deleted") and p["type"] == "arc" and p.get("semantic") in ("single_leaf_door", "double_leaf_door")
    ]

    def _overlaps_existing(cx: float, cy: float, r: float, added: list[tuple[float, float, float]]) -> bool:
        for ex, ey, er in existing_circles + added:
            if math.hypot(cx - ex, cy - ey) < max(8.0, 0.45 * min(r, er)) and abs(r - er) < max(4.5, 0.25 * r):
                return True
        for dx, dy, dr in door_arcs:
            if math.hypot(cx - dx, cy - dy) < 12.0 and abs(r - dr) < 8.0:
                return True
        return False

    props: list[Proposal] = []
    added_circles: list[tuple[float, float, float]] = []

    # 1. Stitch co-circular / broken annotation/unlabeled arcs
    cand_arcs = [
        p
        for p in prims
        if not p.get("deleted")
        and p["type"] == "arc"
        and (p.get("semantic") or "").strip() in ("", "annotation")
        and 11.0 <= float(p.get("r", 0.0)) <= 65.0
    ]
    used_arc_ids: set[int] = set()
    for a in cand_arcs:
        if a["id"] in used_arc_ids:
            continue
        cx0, cy0, r0 = float(a["cx"]), float(a["cy"]), float(a["r"])
        grp = [a]
        for b in cand_arcs:
            if b["id"] == a["id"] or b["id"] in used_arc_ids:
                continue
            if math.hypot(float(b["cx"]) - cx0, float(b["cy"]) - cy0) <= max(5.5, 0.16 * r0) and abs(float(b["r"]) - r0) <= max(4.0, 0.14 * r0):
                grp.append(b)
        tot_span = sum(float(g.get("span_deg", 0.0)) for g in grp)
        if len(grp) < 2 and tot_span < 55.0:
            continue
        cx_avg = float(np.mean([g["cx"] for g in grp]))
        cy_avg = float(np.mean([g["cy"] for g in grp]))
        r_avg = float(np.mean([g["r"] for g in grp]))
        if _overlaps_existing(cx_avg, cy_avg, r_avg, added_circles):
            continue
        cx, cy, r, cov = _refine_circle_gn(gray, cx_avg, cy_avg, r_avg)
        if not (11.0 <= r <= 65.0) or cov < 0.85:
            continue
        if _overlaps_existing(cx, cy, r, added_circles):
            continue
        if not _passes_circular_annulus_guard(gray, tmask_b, cx, cy, r):
            continue
        c_new = circle(cx, cy, r, "annotation")
        if not supported(ink, [c_new], 0.82):
            continue
        rem_ids = _collect_circle_removals(prims, gray, tmask_b, cx, cy, r)
        for g in grp:
            if g["id"] not in rem_ids:
                rem_ids.append(g["id"])
            used_arc_ids.add(g["id"])
        box = (cx - r - 2.0, cy - r - 2.0, cx + r + 2.0, cy + r + 2.0)
        props.append(Proposal("circle_stitch", box, add=[c_new], remove=rem_ids))
        added_circles.append((cx, cy, r))

    # 2. Recover missing circles at drawing's recurring standard annotation-circle radii (e.g. grid bubbles)
    annot_r = [
        float(p["r"])
        for p in prims
        if not p.get("deleted")
        and p["type"] == "circle"
        and (p.get("semantic") or "").strip() in ("", "annotation")
        and 11.0 <= float(p.get("r", 0.0)) <= 48.0
    ]
    std_radii: list[float] = []
    if len(annot_r) >= 3:
        annot_r.sort()
        clusters: list[list[float]] = []
        for rv in annot_r:
            if not clusters or rv - clusters[-1][-1] > 1.5:
                clusters.append([rv])
            else:
                clusters[-1].append(rv)
        for cl in clusters:
            if len(cl) >= 3:
                std_radii.append(float(np.median(cl)))

    # Skip overlapping furniture/fixture blocks when recovering axis annotation circles
    block_boxes = [
        tuple(float(v) for v in p["bbox"])
        for p in prims
        if not p.get("deleted")
        and (p.get("semantic") or "").strip()
        in ("bed", "table", "chair", "sofa", "toilet", "sink", "bathtub", "squat_toilet", "urinal", "stairs", "door")
    ]

    def _in_block_box(cx: float, cy: float, r: float) -> bool:
        bx0, by0, bx1, by1 = cx - r, cy - r, cx + r, cy + r
        for ax0, ay0, ax1, ay1 in block_boxes:
            if bx0 <= ax1 and ax0 <= bx1 and by0 <= ay1 and ay0 <= by1:
                return True
        return False

    if std_radii:
        s = 2
        clean = _build_grid_peeled_ink(gray, tmask, prims)
        dark_raw = (gray < 175).astype(np.float32)
        dark_ds = (cv2.resize(dark_raw, (W // s, H // s), interpolation=cv2.INTER_AREA) > 0.14).astype(np.float32)
        clean_ds = (cv2.resize((clean < 175).astype(np.float32), (W // s, H // s), interpolation=cv2.INTER_AREA) > 0.14).astype(np.float32)
        sup = np.zeros((H // s, W // s), dtype=np.uint8)
        for ex, ey, er in existing_circles + added_circles:
            cv2.circle(sup, (int(round(ex / s)), int(round(ey / s))), max(4, int(round(0.6 * er / s))), 1, -1)

        cands: list[tuple[float, float, float, float]] = []
        nms_k = np.ones((3, 3), dtype=np.float32)
        for rs in std_radii:
            rds = rs / float(s)
            ksize = int(math.ceil(rds)) * 2 + 5
            kr = ksize // 2
            kern = np.zeros((ksize, ksize), dtype=np.float32)
            ths = np.linspace(0.0, 2.0 * math.pi, max(24, int(round(2.0 * math.pi * rds * 1.4))), endpoint=False)
            pts = {(int(round(kr + rds * math.cos(t))), int(round(kr + rds * math.sin(t)))) for t in ths}
            for xk, yk in pts:
                if 0 <= xk < ksize and 0 <= yk < ksize:
                    kern[yk, xk] = 1.0
            nk = float(kern.sum())
            if nk < 10.0:
                continue
            kern /= nk
            resp_c = cv2.filter2D(clean_ds, -1, kern, borderType=cv2.BORDER_CONSTANT)
            resp_d = cv2.filter2D(dark_ds, -1, kern, borderType=cv2.BORDER_CONSTANT)
            is_peak = resp_d >= cv2.dilate(resp_d, nms_k) - 1e-6
            hits = np.argwhere(is_peak & (resp_c >= 0.40) & (resp_d >= 0.72) & (sup == 0))
            if len(hits) == 0:
                continue
            vals = resp_d[hits[:, 0], hits[:, 1]]
            for idx in np.argsort(-vals)[:80]:
                yi, xi = int(hits[idx, 0]), int(hits[idx, 1])
                cands.append((float(vals[idx]), (xi + 0.5) * s, (yi + 0.5) * s, rs))

        cands.sort(key=lambda z: -z[0])
        for _, cx0, cy0, rs in cands:
            if _overlaps_existing(cx0, cy0, rs, added_circles) or _in_block_box(cx0, cy0, rs):
                continue
            cx, cy, r, cov = _refine_circle_gn(gray, cx0, cy0, rs)
            if abs(r - rs) > max(2.2, 0.12 * rs) or cov < 0.87:
                continue
            if _overlaps_existing(cx, cy, r, added_circles) or _in_block_box(cx, cy, r):
                continue
            if not _passes_circular_annulus_guard(gray, tmask_b, cx, cy, r):
                continue
            c_new = circle(cx, cy, r, "annotation")
            if not supported(ink, [c_new], 0.84):
                continue
            rem_ids = _collect_circle_removals(prims, gray, tmask_b, cx, cy, r)
            box = (cx - r - 2.0, cy - r - 2.0, cx + r + 2.0, cy + r + 2.0)
            props.append(Proposal("circle_axis_recover", box, add=[c_new], remove=rem_ids))
            added_circles.append((cx, cy, r))

    return props


def _prune_axis_circle_tangents(
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    tmask: np.ndarray | None,
) -> list[Proposal]:
    """Prune short sknw tangent/chord artifacts grazing axis-number circles (`8 <= r <= 50`)."""
    H, W = gray.shape[:2]
    tmask_b = np.zeros((H, W), dtype=bool) if tmask is None else (tmask > 0)
    circles = [
        p
        for p in prims
        if not p.get("deleted") and p["type"] == "circle" and 8.0 <= float(p.get("r", 0.0)) <= 50.0
    ]
    if not circles:
        return []

    # Group pruned tangent stubs per host circle so Proposal carries valid add=[host_circle] + remove
    stubs_by_circle: dict[int, list[int]] = {}
    circle_by_id: dict[int, dict[str, Any]] = {int(c["id"]): c for c in circles}
    for l in prims:
        if l.get("deleted") or l["type"] != "line":
            continue
        ps = (l.get("semantic") or "").strip()
        if ps not in ("", "annotation"):
            continue
        L = float(l.get("length", 0.0))
        if L < 2.5 or L >= 38.0:
            continue
        x1, y1, x2, y2 = float(l["x1"]), float(l["y1"]), float(l["x2"]), float(l["y2"])
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if tmask_b[min(H - 1, max(0, int(round(my)))), min(W - 1, max(0, int(round(mx))))]:
            continue
        dx, dy = (x2 - x1) / max(1e-6, L), (y2 - y1) / max(1e-6, L)

        for c in circles:
            r = float(c["r"])
            cx, cy = float(c["cx"]), float(c["cy"])
            if L > 1.8 * r:
                continue
            d1 = math.hypot(x1 - cx, y1 - cy)
            d2 = math.hypot(x2 - cx, y2 - cy)
            dm = math.hypot(mx - cx, my - cy)
            if dm > r + 4.5 or max(d1, d2) > r + 4.8 or min(d1, d2) < r - 5.5:
                continue
            d_perp = abs((cx - x1) * (-dy) + (cy - y1) * dx)
            if not (r - 3.5 <= d_perp <= r + 3.5):
                continue
            ts = np.linspace(0.0, 1.0, max(8, int(round(L)) + 1))
            pxs = np.clip(np.round(x1 + ts * (x2 - x1)).astype(int), 0, W - 1)
            pys = np.clip(np.round(y1 + ts * (y2 - y1)).astype(int), 0, H - 1)
            dists = np.hypot(pxs - cx, pys - cy)
            non_rim_dark = int(((np.abs(dists - r) > 2.6) & (gray[pys, pxs] < 170)).sum())
            if non_rim_dark == 0:
                stubs_by_circle.setdefault(int(c["id"]), []).append(int(l["id"]))
                break

    props: list[Proposal] = []
    for cid, rids in stubs_by_circle.items():
        c = circle_by_id[cid]
        cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
        c_sem = (c.get("semantic") or "").strip() or "annotation"
        c_clone = circle(cx, cy, r, c_sem)
        box = (cx - r - 2.0, cy - r - 2.0, cx + r + 2.0, cy + r + 2.0)
        props.append(Proposal("axis_circle_tangent_prune", box, add=[c_clone], remove=[cid] + rids))
    return props


def propose_circles(
    gray: np.ndarray,
    ink: np.ndarray,
    prims: list[dict[str, Any]],
    tmask: np.ndarray | None,
    *,
    enable_recover: bool = True,
    enable_tangent_prune: bool = True,
) -> list[Proposal]:
    """Run P1 circle recovery & axis-circle tangent-stub pruning."""
    props: list[Proposal] = []
    if enable_recover:
        props.extend(_stitch_and_recover_circles(gray, ink, prims, tmask))
    if enable_tangent_prune:
        props.extend(_prune_axis_circle_tangents(gray, prims, tmask))
    return [p for p in props if valid_patch(ink, prims, p)]
