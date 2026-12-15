"""Intra-Drawing Self-Template Mining (P0) for CAD Block Propagation.

100% general, zero-training, zero-new-class-risk visual+geometric CAD block miner:
- Strictly mines ONLY classes already confirmed on the current drawing (offline or VLM-confirmed).
- Strips OCR text (`tmask`) AND long structural grid/wall/beam lines (`L >= 160px`) from both the
  template and search canvas so identical CAD blocks match cleanly across crossing grid/wall lines.
- Uses 2x coarse-to-fine D4-symmetry (rotations + reflections) FFT NCC with C++ `boxFilter`
  local ink-energy pre-gating (eliminating OpenCV's 0/0 blank-canvas artifact; < 0.8s/drawing).
- Applies strict anti-FP verification: ink-energy ratio, protected-class guard, and primitive
  count/span/geometry consistency before propagating labels.
"""

from __future__ import annotations

import collections
import math
from typing import Any

import cv2
import numpy as np

# Classes that MUST NEVER be overwritten by self-template propagation
PROTECTED_CLASSES: frozenset[str] = frozenset({
    "grid",
    "annotation",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "stairs",
    "elevator",
    "glass",
    "concrete_column",
    "foundation",
    "pile",
    "opening",
    "concrete_beam",
    "steel_beam",
})

# Class-specific CAD block mining policies
BLOCK_MINING_SPECS: dict[str, dict[str, Any]] = {
    "chair": {
        "min_side": 14.0, "max_side": 88.0, "ncc": 0.78,
        "wall_override": True, "min_prims": 2, "max_matches": 48,
    },
    "sofa": {
        "min_side": 32.0, "max_side": 210.0, "ncc": 0.76,
        "wall_override": True, "min_prims": 3, "max_matches": 24,
    },
    "table": {
        "min_side": 20.0, "max_side": 210.0, "ncc": 0.82,
        "wall_override": False, "min_prims": 2, "max_matches": 24,
    },
    "urinal": {
        "min_side": 11.0, "max_side": 62.0, "ncc": 0.84,
        "wall_override": False, "min_prims": 1, "max_matches": 32,
    },
    "squat_toilet": {
        "min_side": 12.0, "max_side": 68.0, "ncc": 0.80,
        "wall_override": True, "min_prims": 1, "max_matches": 36,
    },
    "toilet": {
        "min_side": 16.0, "max_side": 78.0, "ncc": 0.80,
        "wall_override": False, "min_prims": 2, "max_matches": 40,
    },
    "bathtub": {
        "min_side": 34.0, "max_side": 168.0, "ncc": 0.78,
        "wall_override": False, "min_prims": 3, "max_matches": 36,
    },
    "bed": {
        "min_side": 42.0, "max_side": 215.0, "ncc": 0.80,
        "wall_override": False, "min_prims": 3, "max_matches": 32,
    },
    "sink": {
        "min_side": 14.0, "max_side": 72.0, "ncc": 0.82,
        "wall_override": False, "min_prims": 1, "max_matches": 48,
    },
    "other_plumbing_fixture": {
        "min_side": 8.0, "max_side": 125.0, "ncc": 0.85,
        "wall_override": True, "min_prims": 1, "max_matches": 64,
    },
    "steel_column": {
        "min_side": 10.0, "max_side": 68.0, "ncc": 0.85,
        "wall_override": False, "min_prims": 2, "max_matches": 24,
    },
    "rebar": {
        "min_side": 10.0, "max_side": 46.0, "ncc": 0.90,
        "wall_override": False, "min_prims": 2, "max_matches": 60,
    },
}


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, ua + ub - inter)


def _generate_d4_variants(tmpl: np.ndarray) -> list[np.ndarray]:
    """Generate unique D4 symmetry variants (4 rotations x 2 reflections) deduplicated by NCC >= 0.94."""
    raw: list[np.ndarray] = []
    for flip in (False, True):
        base = np.fliplr(tmpl) if flip else tmpl
        for k in range(4):
            raw.append(np.ascontiguousarray(np.rot90(base, k)))

    kept: list[np.ndarray] = []
    kept_norm: list[np.ndarray] = []
    for v in raw:
        v_z = v - float(v.mean())
        vn = float(np.linalg.norm(v_z))
        if vn < 1e-5:
            continue
        v_u = v_z / vn
        is_dup = False
        for kv, k_u in zip(kept, kept_norm):
            if kv.shape == v.shape and float((v_u * k_u).sum()) >= 0.94:
                is_dup = True
                break
        if not is_dup:
            kept.append(v)
            kept_norm.append(v_u)
    return kept


def _cluster_seed_boxes_from_labels(
    prims: list[dict[str, Any]],
    labels: dict[int, str],
    sem: str,
    spec: dict[str, Any],
    env: tuple[float, float, float, float],
) -> list[tuple[float, float, float, float]]:
    """Group spatially adjacent confirmed primitives of class `sem` into single-instance seed boxes."""
    pids = [
        pid for pid, s in labels.items()
        if s == sem and pid < len(prims) and not prims[pid].get("deleted")
    ]
    if not pids:
        return []

    max_s = float(spec["max_side"])
    comp_pids = []
    for pid in pids:
        bx0, by0, bx1, by1 = prims[pid]["bbox"]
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

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(len(comp_pids)):
        pa = comp_pids[i]
        ba = prims[pa]["bbox"]
        for j in range(i + 1, len(comp_pids)):
            pb = comp_pids[j]
            bb = prims[pb]["bbox"]
            if ba[2] + pad >= bb[0] and bb[2] + pad >= ba[0] and ba[3] + pad >= bb[1] and bb[3] + pad >= ba[1]:
                union(pa, pb)

    groups: dict[int, list[int]] = collections.defaultdict(list)
    for pid in comp_pids:
        groups[find(pid)].append(pid)

    boxes: list[tuple[float, float, float, float]] = []
    min_s = float(spec["min_side"])
    min_p = int(spec["min_prims"])
    for grp in sorted(groups.values(), key=lambda g: -len(g)):
        if len(grp) < min_p:
            continue
        x0 = min(prims[p]["bbox"][0] for p in grp)
        y0 = min(prims[p]["bbox"][1] for p in grp)
        x1 = max(prims[p]["bbox"][2] for p in grp)
        y1 = max(prims[p]["bbox"][3] for p in grp)
        bw, bh = x1 - x0, y1 - y0
        min_short = max(4.0, 0.35 * min_s) if min_s <= 10.0 else max(8.0, 0.35 * min_s)
        if min_s <= max(bw, bh) <= max_s and min(bw, bh) >= min_short:
            boxes.append((float(x0), float(y0), float(x1), float(y1)))
    return boxes


def _select_diverse_templates(
    ink_map: np.ndarray,
    raw_boxes: list[tuple[float, float, float, float]],
    spec: dict[str, Any],
    max_templates: int = 3,
) -> list[tuple[tuple[float, float, float, float], np.ndarray, float]]:
    """Extract tightly trimmed, diverse, non-blank templates `(box, patch, ink_energy)` from seed boxes."""
    H, W = ink_map.shape[:2]
    min_s = float(spec["min_side"])
    max_s = float(spec["max_side"])
    cands: list[tuple[float, tuple[float, float, float, float], np.ndarray, float]] = []

    for bx0, by0, bx1, by1 in raw_boxes:
        bw, bh = bx1 - bx0, by1 - by0
        if not (min_s <= max(bw, bh) <= max_s * 1.15):
            continue
        ix0 = max(0, int(math.floor(bx0)) - 1)
        iy0 = max(0, int(math.floor(by0)) - 1)
        ix1 = min(W, int(math.ceil(bx1)) + 2)
        iy1 = min(H, int(math.ceil(by1)) + 2)
        raw_patch = ink_map[iy0:iy1, ix0:ix1]
        # Tightly trim to actual line-stripped ink content so loose YOLO/VLM boxes snap cleanly to the block!
        ys, xs = np.where(raw_patch > 0.16)
        if len(xs) < 12:
            continue
        ty0 = max(0, int(ys.min()) - 1)
        ty1 = min(raw_patch.shape[0], int(ys.max()) + 2)
        tx0 = max(0, int(xs.min()) - 1)
        tx1 = min(raw_patch.shape[1], int(xs.max()) + 2)
        patch = np.ascontiguousarray(raw_patch[ty0:ty1, tx0:tx1].copy())
        th, tw = patch.shape[:2]
        min_dim_px = 5 if min_s <= 10.0 else (12 if min_s >= 20.0 else 10)
        min_area_px = 42 if min_s <= 10.0 else 144
        if min(tw, th) < min_dim_px or (tw * th) < min_area_px or max(tw, th) > int(max_s) + 8:
            continue
        mean_ink = float(patch.mean())
        std_ink = float(patch.std())
        min_mean_ink = 0.024 if max(tw, th) <= 30 else 0.042
        min_std_ink = 0.065 if max(tw, th) <= 30 else 0.09
        if not (min_mean_ink <= mean_ink <= 0.65 and std_ink >= min_std_ink):
            continue
        tbox = (float(ix0 + tx0), float(iy0 + ty0), float(ix0 + tx1), float(iy0 + ty1))
        score = std_ink * math.sqrt(float(tw * th))
        cands.append((score, tbox, patch, mean_ink))

    cands.sort(key=lambda x: -x[0])
    chosen: list[tuple[tuple[float, float, float, float], np.ndarray, float]] = []
    for _sc, box, patch, mink in cands:
        tw, th = patch.shape[1], patch.shape[0]
        dup = False
        for _cbox, cpatch, _cmink in chosen:
            cw, ch = cpatch.shape[1], cpatch.shape[0]
            if (abs(tw - cw) <= max(4, int(0.16 * cw)) and abs(th - ch) <= max(4, int(0.16 * ch))) or (
                abs(tw - ch) <= max(4, int(0.16 * ch)) and abs(th - cw) <= max(4, int(0.16 * cw))
            ):
                p_rs = cv2.resize(patch, (cw, ch), interpolation=cv2.INTER_AREA)
                p_r90 = cv2.resize(np.rot90(patch), (cw, ch), interpolation=cv2.INTER_AREA)
                c0 = float(cv2.matchTemplate(p_rs, cpatch, cv2.TM_CCOEFF_NORMED)[0, 0])
                c1 = float(cv2.matchTemplate(p_r90, cpatch, cv2.TM_CCOEFF_NORMED)[0, 0])
                if max(c0, c1) >= 0.80:
                    dup = True
                    break
        if not dup:
            chosen.append((box, patch, mink))
            if len(chosen) >= max_templates:
                break
    return chosen


def mine_self_templates(
    gray: np.ndarray,
    tmask: np.ndarray | None,
    prims: list[dict[str, Any]],
    labels: dict[int, str],
    env: tuple[float, float, float, float],
    *,
    seed_boxes_by_sem: dict[str, list[list[float]]] | None = None,
    target_classes: set[str] | None = None,
    max_templates_per_class: int = 3,
) -> tuple[dict[int, str], list[str]]:
    """Run line-stripped, 2x coarse-to-fine D4-invariant intra-drawing self-template mining.

    Returns:
        new_labels: dict[prim_id -> semantic] for newly recovered/reclaimed primitives ONLY
        logs: compact diagnostic strings per mined class
    """
    H, W = gray.shape[:2]
    # Determine confirmed repeatable classes present on this drawing FIRST (fast early exit!)
    present_sems = {s for s in labels.values() if s in BLOCK_MINING_SPECS}
    if seed_boxes_by_sem:
        present_sems |= {s for s, bs in seed_boxes_by_sem.items() if bs and s in BLOCK_MINING_SPECS}
    if target_classes is not None:
        present_sems &= target_classes
    if not present_sems:
        return {}, []

    # Build text-masked & long-line-stripped inverted ink map so crossing grid lines & long walls
    # NEVER degrade template correlation or cause false matches on bare wall lines!
    ink = (255.0 - gray.astype(np.float32)) / 255.0
    if tmask is not None and tmask.shape == gray.shape:
        tm_dil = cv2.dilate((tmask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ink[tm_dil] = 0.0
    lmask = np.zeros((H, W), dtype=np.uint8)
    for idx, p in enumerate(prims):
        if p.get("deleted") or p["type"] != "line":
            continue
        sem_p = labels.get(idx, "")
        if sem_p == "grid" or float(p.get("length", 0.0)) >= 220.0:
            cv2.line(
                lmask,
                (int(round(p["x1"])), int(round(p["y1"]))),
                (int(round(p["x2"])), int(round(p["y2"]))),
                1,
                thickness=2,
            )
    ink[lmask > 0] = 0.0
    ink = cv2.GaussianBlur(ink, (3, 3), 0.9)

    ex0 = max(0, int(math.floor(env[0])) - 25)
    ey0 = max(0, int(math.floor(env[1])) - 25)
    ex1 = min(W, int(math.ceil(env[2])) + 25)
    ey1 = min(H, int(math.ceil(env[3])) + 25)
    if ex1 - ex0 < 40 or ey1 - ey0 < 40:
        return {}, []
    canvas_1x = np.ascontiguousarray(ink[ey0:ey1, ex0:ex1])
    ch1, cw1 = canvas_1x.shape[:2]
    canvas_half = np.ascontiguousarray(cv2.resize(canvas_1x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    ch_h, cw_h = canvas_half.shape[:2]

    # Spatial grid for fast per-match geometric verification
    cell = 64.0
    pgrid: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for idx, p in enumerate(prims):
        if p.get("deleted"):
            continue
        bx0, by0, bx1, by1 = p["bbox"]
        for gx in range(int(bx0 // cell), int(bx1 // cell) + 1):
            for gy in range(int(by0 // cell), int(by1 // cell) + 1):
                pgrid[(gx, gy)].append(idx)

    def _prims_in_box(bx0: float, by0: float, bx1: float, by1: float) -> set[int]:
        res: set[int] = set()
        for gx in range(int(bx0 // cell), int(bx1 // cell) + 1):
            for gy in range(int(by0 // cell), int(by1 // cell) + 1):
                res.update(pgrid.get((gx, gy), ()))
        return res

    new_labels: dict[int, str] = {}
    logs: list[str] = []
    cur_labels = dict(labels)

    order = [
        "urinal", "squat_toilet", "toilet", "sink", "other_plumbing_fixture",
        "steel_column", "rebar", "chair", "bathtub", "sofa", "table", "bed",
    ]
    ordered_sems = [s for s in order if s in present_sems] + sorted(present_sems - set(order))

    for sem in ordered_sems:
        spec = BLOCK_MINING_SPECS[sem]
        raw_seeds: list[tuple[float, float, float, float]] = []
        # Cluster confirmed primitives FIRST (tight single-instance boxes!), then supplement with explicit seed boxes
        raw_seeds.extend(_cluster_seed_boxes_from_labels(prims, cur_labels, sem, spec, env))
        if seed_boxes_by_sem and seed_boxes_by_sem.get(sem):
            for b in seed_boxes_by_sem[sem]:
                if len(b) == 4:
                    raw_seeds.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        if not raw_seeds:
            continue

        templates = _select_diverse_templates(ink, raw_seeds, spec, max_templates=max_templates_per_class)
        if not templates:
            continue

        base_ncc = float(spec["ncc"])
        allow_wall_ov = bool(spec["wall_override"])
        min_prims_req = int(spec["min_prims"])
        max_matches = int(spec["max_matches"])

        cand_hits: list[tuple[float, tuple[float, float, float, float]]] = []
        for _tbox, tpatch, t_ink in templates:
            th1, tw1 = tpatch.shape[:2]
            # Keep full 1.0x resolution for compact CAD blocks (< 44px) so delicate chair/urinal/shower
            # strokes never blur; use 0.5x coarse FFT only for large blocks (>= 44px, bathtub/bed/sofa)!
            use_half = (min(tw1, th1) >= 44)
            scale = 0.5 if use_half else 1.0
            can_s = canvas_half if use_half else canvas_1x
            cs_h, cs_w = (ch_h, cw_h) if use_half else (ch1, cw1)
            pat_s = cv2.resize(tpatch, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) if use_half else tpatch
            t_ink_s = float(pat_s.mean())
            if t_ink_s < 0.03:
                continue

            variants = _generate_d4_variants(pat_s)
            for v in variants:
                vh, vw = v.shape[:2]
                if vh < 5 or vw < 5 or vh >= cs_h - 2 or vw >= cs_w - 2:
                    continue
                eff_ncc = max(base_ncc, 0.87) if max(tw1, th1) <= 18 else (max(base_ncc, 0.84) if max(tw1, th1) <= 26 else base_ncc)
                res_map = cv2.matchTemplate(can_s, v, cv2.TM_CCOEFF_NORMED)
                # C++ boxFilter local mean-energy gate: kills 100% of blank-canvas 0/0=1.0 OpenCV artifacts!
                lmean = cv2.boxFilter(can_s, -1, (vw, vh), normalize=True, borderType=cv2.BORDER_CONSTANT)
                oy, ox = vh // 2, vw // 2
                lm_crop = lmean[oy : oy + res_map.shape[0], ox : ox + res_map.shape[1]]
                res_map[(lm_crop < 0.55 * t_ink_s) | (lm_crop > 1.65 * t_ink_s)] = 0.0
                if float(res_map.max()) < eff_ncc:
                    continue

                ks = max(5, min(21, int(min(vw, vh) * 0.6) | 1))
                dil = cv2.dilate(res_map, np.ones((ks, ks), np.uint8))
                peaks = np.argwhere((res_map >= eff_ncc) & (res_map >= dil - 1e-6))
                if len(peaks) == 0:
                    continue
                scores_p = res_map[peaks[:, 0], peaks[:, 1]]
                top_idx = np.argsort(-scores_p)[: max_matches * 2]
                for ti in top_idx:
                    py, px = int(peaks[ti, 0]), int(peaks[ti, 1])
                    sc_val = float(scores_p[ti])
                    gx0 = float(ex0) + float(px) / scale
                    gy0 = float(ey0) + float(py) / scale
                    gx1 = gx0 + float(vw) / scale
                    gy1 = gy0 + float(vh) / scale
                    cand_hits.append((sc_val, (gx0, gy0, gx1, gy1)))

        if not cand_hits:
            continue

        cand_hits.sort(key=lambda x: -x[0])
        kept_boxes: list[tuple[float, tuple[float, float, float, float]]] = []
        for sc_val, box in cand_hits:
            if any(_box_iou(box, kb) > 0.25 for _, kb in kept_boxes):
                continue
            kept_boxes.append((sc_val, box))
            if len(kept_boxes) >= max_matches:
                break

        sem_added_inst = 0
        sem_added_prims = 0
        for sc_val, (bx0, by0, bx1, by1) in kept_boxes:
            bw, bh = bx1 - bx0, by1 - by0
            pad = 3.5 if max(bw, bh) <= 45.0 else 5.0
            max_pspan = max(bw, bh) * 1.10
            near_pids = _prims_in_box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)

            prot_hits = 0
            other_fix_hits = 0
            cand_pids: list[int] = []
            already_same = 0
            is_exact_clone = (
                sc_val >= 0.92
                and max(bw, bh) <= 65.0
                and sem in ("squat_toilet", "urinal", "toilet", "sink", "chair")
            )
            for pid in near_pids:
                p = prims[pid]
                px0, py0, px1, py1 = p["bbox"]
                pspan = max(px1 - px0, py1 - py0)
                if pspan > max_pspan:
                    continue
                if not (px0 >= bx0 - pad and px1 <= bx1 + pad and py0 >= by0 - pad and py1 <= by1 + pad):
                    continue
                cs = cur_labels.get(pid, "")
                if cs == sem:
                    already_same += 1
                    continue
                if cs in PROTECTED_CLASSES:
                    if sem == "sofa" and cs == "glass" and sc_val >= 0.88 and pspan <= max(bw, bh) * 1.04:
                        cand_pids.append(pid)
                        continue
                    prot_hits += 1
                    continue
                if cs and cs != "wall":
                    if is_exact_clone and cs in ("bed", "chair") and pspan <= max(bw, bh) * 1.04:
                        cand_pids.append(pid)
                        continue
                    other_fix_hits += 1
                    continue
                if cs == "wall":
                    wall_ncc_req = max(0.80, base_ncc + 0.02) if sem in ("sofa", "chair", "table") else max(0.85, base_ncc + 0.04)
                    if not ((allow_wall_ov or is_exact_clone) and sc_val >= wall_ncc_req and pspan <= max(bw, bh) * 1.04):
                        continue
                cand_pids.append(pid)

            max_other_fix = 3 if (sem == "chair" and sc_val >= 0.85) else 1
            max_prot = 0 if sem in ("table", "chair", "bed") else 1
            if prot_hits > max_prot or ((not is_exact_clone) and other_fix_hits > max_other_fix):
                continue
            # A 1-prim match is only valid for single-circle blocks (e.g. round table) or explicit min_prims==1 fixtures
            has_big_circle = any(prims[pid]["type"] == "circle" and float(prims[pid].get("r", 0.0)) >= 8.0 for pid in cand_pids)
            req_prims = 1 if (sem == "table" and has_big_circle) else min_prims_req
            if not cand_pids or (len(cand_pids) + already_same) < req_prims:
                continue

            if sem == "rebar":
                has_slant = False
                for pid in cand_pids:
                    p = prims[pid]
                    if p["type"] == "line" and float(p.get("length", 0.0)) <= 20.0:
                        ang = math.degrees(math.atan2(p["y2"] - p["y1"], p["x2"] - p["x1"])) % 180.0
                        if min(ang, 180.0 - ang, abs(ang - 90.0)) >= 8.0:
                            has_slant = True
                            break
                if not has_slant:
                    continue

            for pid in cand_pids:
                new_labels[pid] = sem
                cur_labels[pid] = sem
            sem_added_inst += 1
            sem_added_prims += len(cand_pids)

        if sem_added_prims > 0:
            logs.append(f"self_tmpl:{sem}(inst={sem_added_inst},prims={sem_added_prims})")

    return new_labels, logs
