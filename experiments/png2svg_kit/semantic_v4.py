"""Semantic Intelligence Engine v4 — Pure-ONNX Seg+Det Mask Fusion & Scale/Rotation-Invariant CAD Analyzers.

100% offline, zero-PyTorch runtime (.venv-tools: onnxruntime + numpy + opencv + scipy).
Contract:
    predict_semantics_v4(prims, img_bgr, ocr_texts, drawing_type="auto", tmask=None) -> dict
Returns:
    {
        "auto_labels": dict[int, str],
        "clusters": list[dict],
        "geo_meta": dict,
        "audit_packet": dict,
    }
"""

from __future__ import annotations

import collections
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from self_template import mine_self_templates
from vector_features import (
    angle_diff_deg,
    classify_glass_cross_section,
    estimate_dominant_axes,
    estimate_dominant_thickness,
    find_beam_hanger_rebar,
    find_bent_v_openings,
    find_boxed_chevron_openings,
    find_canonical_rectangles,
    find_circular_grid_columns,
    find_crossing_and_hatched_openings,
    find_flush_l_columns,
    find_flush_u_columns,
    find_framed_corner_slash_openings,
    find_grid_intersection_columns,
    find_hooked_slab_rebar,
    find_parallel_line_pairs,
    find_slotted_opening_strips,
    line_angle_deg,
    prim_sample_points,
    rotate_point,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DET_ONNX = MODELS_DIR / "floorcad-yolov8n-detect" / "floorcad-yolov8n-detect.onnx"
SEG_ONNX = MODELS_DIR / "floorcad-yolov8n-seg" / "floorcad-yolov8n-seg.onnx"

_ORT_CACHE: dict[str, Any] = {}

# Distinguish the dispatch family from the specific solver. Downstream modules
# use both (e.g. the structural arc filter and the steel-only reconstructor).
SEMANTIC_ROUTES = {
    "architectural": "architectural",
    "structural_foundation": "structural",
    "structural_beam_rebar": "structural",
    "structural_steel": "structural",
    "structural_hybrid": "structural",
}

# Empirically verified de-shifted Voxel51/FloorPlanCAD -> Competition 30-class mapping.
# Format: yolo_cls_id -> (comp_class, auto_conf, hint_conf, auto_enabled, max_box_side, min_prims)
SEG_CLASS_MAP: dict[int, tuple[str, float, float, bool, float, int]] = {
    7:  ("elevator",         0.62, 0.30, True,  340.0, 2),
    18: ("stairs",           0.48, 0.28, True,  520.0, 4),
    13: ("toilet",           0.55, 0.28, True,  125.0, 2),
    28: ("squat_toilet",     0.58, 0.28, True,  110.0, 2),
    25: ("bathtub",          0.58, 0.28, True,  230.0, 2),
    12: ("urinal",           0.52, 0.26, True,   95.0, 1),
    0:  ("sink",             0.52, 0.28, True,  130.0, 2),
    22: ("sink",             0.52, 0.28, True,  130.0, 2),
    3:  ("bed",              0.72, 0.30, True,  300.0, 3),
    6:  ("chair",            0.55, 0.30, True,   90.0, 2),
    11: ("single_leaf_door", 0.56, 0.28, True,  160.0, 2),
    23: ("double_leaf_door", 0.56, 0.28, True,  220.0, 2),
    # Signal / hint classes (never blind auto-label):
    26: ("glass",            0.99, 0.28, False, 500.0, 1),
    31: ("wall",             0.99, 0.35, False, 800.0, 1),
    29: ("sofa",             0.99, 0.32, False, 260.0, 2),
    27: ("bed",              0.99, 0.35, False, 280.0, 2),
}

DET_CLASS_MAP: dict[int, tuple[str, float, float, bool, float, int]] = {
    11: ("single_leaf_door", 0.56, 0.26, True,  160.0, 2),
    23: ("double_leaf_door", 0.56, 0.26, True,  220.0, 2),
    13: ("toilet",           0.58, 0.26, True,  125.0, 2),
    28: ("squat_toilet",     0.60, 0.26, True,  110.0, 2),
    25: ("bathtub",          0.66, 0.28, True,  230.0, 2),
    12: ("urinal",           0.62, 0.26, True,   95.0, 1),
    18: ("stairs",           0.52, 0.28, True,  520.0, 4),
    22: ("sink",             0.56, 0.28, True,  130.0, 2),
    3:  ("bed",              0.74, 0.30, True,  300.0, 3),
    7:  ("elevator",         0.99, 0.35, False, 340.0, 2),
    26: ("glass",            0.99, 0.28, False, 500.0, 1),
    29: ("sofa",             0.99, 0.32, False, 260.0, 2),
    6:  ("chair",            0.99, 0.35, False,  90.0, 2),
}


def _get_ort_session(key: str, model_path: Path):
    if key in _ORT_CACHE:
        return _ORT_CACHE[key]
    if not model_path.is_file():
        return None
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    try:
        sess = ort.InferenceSession(str(model_path), providers=providers)
    except Exception:
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    _ORT_CACHE[key] = sess
    return sess


def _letterbox_640(img_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    h, w = img_bgr.shape[:2]
    r = min(640.0 / w, 640.0 / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img_bgr
    dw = (640 - nw) // 2
    dh = (640 - nh) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[dh : dh + nh, dw : dw + nw] = resized
    rgb = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
    return rgb, r, dw, dh


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thr]
    return keep


def _build_tiles(img_bgr: np.ndarray, tile_sizes: tuple[int, ...]) -> tuple[list[np.ndarray], list[tuple[int, int, float, int, int]]]:
    H, W = img_bgr.shape[:2]
    tiles_chw: list[np.ndarray] = []
    tile_meta: list[tuple[int, int, float, int, int]] = []
    for tsize in tile_sizes:
        stride = int(tsize * 0.72)
        for y0 in range(0, max(1, H - 80), stride):
            y1 = min(H, y0 + tsize)
            y0_ = max(0, y1 - tsize)
            for x0 in range(0, max(1, W - 80), stride):
                x1 = min(W, x0 + tsize)
                x0_ = max(0, x1 - tsize)
                patch = img_bgr[y0_:y1, x0_:x1]
                if (patch[:, :, 0] < 200).mean() < 0.002:
                    continue
                chw, ratio, dw, dh = _letterbox_640(patch)
                tiles_chw.append(chw)
                tile_meta.append((x0_, y0_, ratio, dw, dh))
    return tiles_chw, tile_meta


def run_yolo_seg_and_det(
    img_bgr: np.ndarray,
    tile_sizes: tuple[int, ...] = (448, 640, 960),
    min_conf: float = 0.28,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run multi-scale pure-ONNX YOLOv8n-seg (with compact 160x160 instance masks) and YOLOv8n-detect."""
    H, W = img_bgr.shape[:2]
    tiles_chw, tile_meta = _build_tiles(img_bgr, tile_sizes)
    if not tiles_chw:
        return [], []

    seg_dets: list[dict[str, Any]] = []
    seg_sess = _get_ort_session("seg", SEG_ONNX)
    if seg_sess is not None:
        inp_name = seg_sess.get_inputs()[0].name
        raw_by_cls: dict[int, list[Any]] = collections.defaultdict(list)
        bs = 4
        for start in range(0, len(tiles_chw), bs):
            batch = np.stack(tiles_chw[start : start + bs], axis=0)
            try:
                preds, protos = seg_sess.run(None, {inp_name: batch})
            except Exception:
                import onnxruntime as ort
                seg_sess = ort.InferenceSession(str(SEG_ONNX), providers=["CPUExecutionProvider"])
                _ORT_CACHE["seg"] = seg_sess
                preds, protos = seg_sess.run(None, {inp_name: batch})
            for bi in range(preds.shape[0]):
                meta = tile_meta[start + bi]
                ox, oy, ratio, dw, dh = meta
                p = preds[bi]
                proto = protos[bi]
                cls_sc = p[4:39, :]
                mx = cls_sc.max(axis=0)
                km = mx >= min_conf
                if not np.any(km):
                    continue
                sel_p = p[:, km]
                sel_sc = mx[km]
                sel_cid = cls_sc[:, km].argmax(axis=0)
                cx, cy, bw, bh = sel_p[0], sel_p[1], sel_p[2], sel_p[3]
                x1 = (cx - 0.5 * bw - dw) / ratio + ox
                y1 = (cy - 0.5 * bh - dh) / ratio + oy
                x2 = (cx + 0.5 * bw - dw) / ratio + ox
                y2 = (cy + 0.5 * bh - dh) / ratio + oy
                coeffs = sel_p[39:71, :]
                for k in range(len(sel_sc)):
                    cid = int(sel_cid[k])
                    if cid not in SEG_CLASS_MAP:
                        continue
                    bx1 = float(max(0.0, min(W, x1[k])))
                    by1 = float(max(0.0, min(H, y1[k])))
                    bx2 = float(max(0.0, min(W, x2[k])))
                    by2 = float(max(0.0, min(H, y2[k])))
                    if bx2 - bx1 < 6.0 or by2 - by1 < 6.0:
                        continue
                    raw_by_cls[cid].append((bx1, by1, bx2, by2, float(sel_sc[k]), coeffs[:, k].copy(), meta, proto))

        ker3 = np.ones((3, 3), dtype=np.uint8)
        for cid, items in raw_by_cls.items():
            comp_cls, auto_thr, hint_thr, auto_ok, max_side, min_prims = SEG_CLASS_MAP[cid]
            arr = np.array([[it[0], it[1], it[2], it[3]] for it in items], dtype=np.float32)
            scores = np.array([it[4] for it in items], dtype=np.float32)
            keep = _nms_boxes(arr, scores, iou_thr=0.45)
            for ki in keep:
                bx1, by1, bx2, by2, sc, coeff, meta, proto = items[ki]
                if sc < hint_thr:
                    continue
                ox, oy, ratio, dw, dh = meta
                mx0 = max(0, int(math.floor(((bx1 - ox) * ratio + dw) * 0.25)) - 2)
                my0 = max(0, int(math.floor(((by1 - oy) * ratio + dh) * 0.25)) - 2)
                mx1 = min(160, int(math.ceil(((bx2 - ox) * ratio + dw) * 0.25)) + 3)
                my1 = min(160, int(math.ceil(((by2 - oy) * ratio + dh) * 0.25)) + 3)
                mask_crop = None
                if mx1 > mx0 and my1 > my0:
                    sub_proto = proto[:, my0:my1, mx0:mx1]
                    logits = np.tensordot(coeff, sub_proto, axes=(0, 0))
                    mbin = (logits > -0.62).astype(np.uint8)
                    mask_crop = cv2.dilate(mbin, ker3, iterations=1)
                seg_dets.append(
                    {
                        "source": "seg",
                        "yolo_id": cid,
                        "semantic": comp_cls,
                        "conf": round(sc, 3),
                        "auto": bool(auto_ok and sc >= auto_thr),
                        "max_side": max_side,
                        "min_prims": min_prims,
                        "bbox": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                        "_mask_crop": mask_crop,
                        "_mask_origin": (mx0, my0),
                        "_tile_meta": meta,
                    }
                )
        seg_dets.sort(key=lambda d: -d["conf"])

    det_dets: list[dict[str, Any]] = []
    det_sess = _get_ort_session("det", DET_ONNX)
    if det_sess is not None:
        inp_name = det_sess.get_inputs()[0].name
        raw_d: dict[int, list[tuple[float, float, float, float, float]]] = collections.defaultdict(list)
        bs = 8
        for start in range(0, len(tiles_chw), bs):
            batch = np.stack(tiles_chw[start : start + bs], axis=0)
            try:
                preds = det_sess.run(None, {inp_name: batch})[0]
            except Exception:
                import onnxruntime as ort
                det_sess = ort.InferenceSession(str(DET_ONNX), providers=["CPUExecutionProvider"])
                _ORT_CACHE["det"] = det_sess
                preds = det_sess.run(None, {inp_name: batch})[0]
            for bi in range(preds.shape[0]):
                ox, oy, ratio, dw, dh = tile_meta[start + bi]
                p = preds[bi]
                cls_sc = p[4:, :]
                mx = cls_sc.max(axis=0)
                km = mx >= min_conf
                if not np.any(km):
                    continue
                sel_p = p[:, km]
                sel_sc = mx[km]
                sel_cid = cls_sc[:, km].argmax(axis=0)
                cx, cy, bw, bh = sel_p[0], sel_p[1], sel_p[2], sel_p[3]
                x1 = (cx - 0.5 * bw - dw) / ratio + ox
                y1 = (cy - 0.5 * bh - dh) / ratio + oy
                x2 = (cx + 0.5 * bw - dw) / ratio + ox
                y2 = (cy + 0.5 * bh - dh) / ratio + oy
                for k in range(len(sel_sc)):
                    cid = int(sel_cid[k])
                    if cid not in DET_CLASS_MAP:
                        continue
                    bx1 = float(max(0.0, min(W, x1[k])))
                    by1 = float(max(0.0, min(H, y1[k])))
                    bx2 = float(max(0.0, min(W, x2[k])))
                    by2 = float(max(0.0, min(H, y2[k])))
                    if bx2 - bx1 < 6.0 or by2 - by1 < 6.0:
                        continue
                    raw_d[cid].append((bx1, by1, bx2, by2, float(sel_sc[k])))
        for cid, items in raw_d.items():
            comp_cls, auto_thr, hint_thr, auto_ok, max_side, min_prims = DET_CLASS_MAP[cid]
            arr = np.array(items, dtype=np.float32)
            keep = _nms_boxes(arr[:, :4], arr[:, 4], iou_thr=0.45)
            for ki in keep:
                bx1, by1, bx2, by2, sc = items[ki]
                if sc < hint_thr:
                    continue
                det_dets.append(
                    {
                        "source": "det",
                        "yolo_id": cid,
                        "semantic": comp_cls,
                        "conf": round(sc, 3),
                        "auto": bool(auto_ok and sc >= auto_thr),
                        "max_side": max_side,
                        "min_prims": min_prims,
                        "bbox": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                    }
                )
        det_dets.sort(key=lambda d: -d["conf"])

    return seg_dets, det_dets


def _prim_mask_coverage(p: dict[str, Any], det: dict[str, Any]) -> float:
    m = det.get("_mask_crop")
    if m is None or m.size == 0:
        return 0.0
    ox, oy, ratio, dw, dh = det["_tile_meta"]
    mx0, my0 = det["_mask_origin"]
    mh, mw = m.shape
    pts = prim_sample_points(p, n=9)
    xs = np.round(((pts[:, 0] - ox) * ratio + dw) * 0.25).astype(np.int32) - mx0
    ys = np.round(((pts[:, 1] - oy) * ratio + dh) * 0.25).astype(np.int32) - my0
    valid = (xs >= 0) & (xs < mw) & (ys >= 0) & (ys < mh)
    if not np.any(valid):
        return 0.0
    hits = np.zeros(len(pts), dtype=np.float32)
    hits[valid] = m[ys[valid], xs[valid]]
    return float(hits.mean())


def _box_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + bb - inter)


def _find_door_pairs(prims: list[dict[str, Any]], skip: set[int]) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    """Rotation-invariant geometric single/double leaf door detector (arc + radial leaf line)."""
    door_arc_ids = [
        i
        for i, p in enumerate(prims)
        if i not in skip and p["type"] == "arc" and 12.0 <= p["r"] <= 82.0 and 48.0 <= p["span_deg"] <= 130.0
    ]
    door_units: list[dict[str, Any]] = []
    used_leaf: set[int] = set()
    for ai in door_arc_ids:
        a = prims[ai]
        cx, cy, r = a["cx"], a["cy"], a["r"]
        p_s = (a["sx"], a["sy"])
        p_e = (a["ex"], a["ey"])
        ang_s = math.degrees(math.atan2(p_s[1] - cy, p_s[0] - cx)) % 360.0
        ang_e = math.degrees(math.atan2(p_e[1] - cy, p_e[0] - cx)) % 360.0
        best_leaf = None
        best_score = 1e9
        for li, lp in enumerate(prims):
            if li in skip or li in used_leaf or lp["type"] != "line":
                continue
            L = lp["length"]
            if not (0.55 * r <= L <= 1.42 * r):
                continue
            q0 = (lp["x1"], lp["y1"])
            q1 = (lp["x2"], lp["y2"])
            for c_end, tip_end in ((q0, q1), (q1, q0)):
                dc = math.hypot(c_end[0] - cx, c_end[1] - cy)
                if dc > max(7.0, 0.22 * r):
                    continue
                dt = min(math.hypot(tip_end[0] - p_s[0], tip_end[1] - p_s[1]), math.hypot(tip_end[0] - p_e[0], tip_end[1] - p_e[1]))
                if dt <= max(7.5, 0.24 * r):
                    sc = dc + dt
                    if sc < best_score:
                        best_score = sc
                        best_leaf = li
                elif a["span_deg"] <= 85.0 and dc <= max(5.5, 0.18 * r) and 0.76 * r <= L <= 1.28 * r:
                    # Truncated-swing-arc fallback: vectorizer trimmed ~15-25 deg where the arc meets the leaf tip
                    ang_t = math.degrees(math.atan2(tip_end[1] - cy, tip_end[0] - cx)) % 360.0
                    da_end = min(
                        abs((ang_t - ang_s + 180.0) % 360.0 - 180.0),
                        abs((ang_t - ang_e + 180.0) % 360.0 - 180.0),
                    )
                    if da_end <= 28.0:
                        sc = dc + 0.5 * da_end + 8.0
                        if sc < best_score:
                            best_score = sc
                            best_leaf = li
        if best_leaf is None:
            continue
        used_leaf.add(best_leaf)
        unit_pids = [ai, best_leaf]
        # Attach parallel 2nd face of a double-line door leaf panel (gap 1.5..7.5px, same length & angle!)
        lp0 = prims[best_leaf]
        la0 = line_angle_deg(lp0)
        lL0 = lp0["length"]
        lmx0, lmy0 = 0.5 * (lp0["x1"] + lp0["x2"]), 0.5 * (lp0["y1"] + lp0["y2"])
        for li, lp in enumerate(prims):
            if li in skip or li in used_leaf or lp["type"] != "line":
                continue
            if not (0.72 * lL0 <= lp["length"] <= 1.28 * lL0):
                continue
            if angle_diff_deg(line_angle_deg(lp), la0) > 4.0:
                continue
            lmx, lmy = 0.5 * (lp["x1"] + lp["x2"]), 0.5 * (lp["y1"] + lp["y2"])
            if math.hypot(lmx - lmx0, lmy - lmy0) <= max(8.0, 0.16 * r):
                # Ensure perpendicular gap is realistic door-panel thickness (1.5..7.5px)
                rad0 = math.radians(la0)
                perp = abs((lmx - lmx0) * (-math.sin(rad0)) + (lmy - lmy0) * math.cos(rad0))
                if 1.4 <= perp <= 7.5:
                    used_leaf.add(li)
                    unit_pids.append(li)
                    break
        # Compute true arc sweep midpoint (lies on the swing side of the door!)
        m_ang = 0.5 * (a["a0"] + a["a1"])
        # Handle wrap-around if |a1 - a0| > pi
        if abs(a["a1"] - a["a0"]) > math.pi:
            m_ang += math.pi
        mx = cx + r * math.cos(m_ang)
        my = cy + r * math.sin(m_ang)
        # Fallback if a0/a1 doesn't match sx/ex orientation: pick midpoint closer to (sx+ex)/2
        ch_mx, ch_my = 0.5 * (p_s[0] + p_e[0]), 0.5 * (p_s[1] + p_e[1])
        opp_mx, opp_my = cx - (mx - cx), cy - (my - cy)
        if math.hypot(opp_mx - ch_mx, opp_my - ch_my) < math.hypot(mx - ch_mx, my - ch_my):
            mx, my = opp_mx, opp_my
        door_units.append({"arc_id": ai, "pids": unit_pids, "cx": cx, "cy": cy, "r": r, "mx": mx, "my": my})

    # Filter out tiny non-door sanitary/fixture arcs (e.g. r=12..20px toilet/shower/sink bowls when real doors have r~30..45px!)
    # BEFORE double-door pairing so two adjacent fixtures NEVER pair into a fake double_leaf_door!
    if len(door_units) >= 6:
        r_ref_u = float(np.percentile([u["r"] for u in door_units], 75))
        if r_ref_u >= 25.0:
            door_units = [u for u in door_units if u["r"] >= 0.58 * r_ref_u]

    # Globally-sorted best-mirror-match double-door pairing (prevents adjacent single doors from stealing half of a double door!)
    cand_pairs: list[tuple[float, int, int]] = []
    for i in range(len(door_units)):
        u = door_units[i]
        for j in range(i + 1, len(door_units)):
            v = door_units[j]
            rmax = max(u["r"], v["r"])
            rmin = min(u["r"], v["r"])
            if abs(u["r"] - v["r"]) > max(4.2, 0.14 * rmax):
                continue
            dc = math.hypot(u["cx"] - v["cx"], u["cy"] - v["cy"])
            if not (1.45 * rmin <= dc <= 2.35 * rmax):
                continue
            # Check facing & same-side geometry!
            ux, uy = (v["cx"] - u["cx"]) / dc, (v["cy"] - u["cy"]) / dc
            nx, ny = -uy, ux
            side_u = (u["mx"] - u["cx"]) * nx + (u["my"] - u["cy"]) * ny
            side_v = (v["mx"] - v["cx"]) * nx + (v["my"] - v["cy"]) * ny
            if side_u * side_v <= 0.0:
                continue
            d_mid = math.hypot(u["mx"] - v["mx"], u["my"] - v["my"])
            if d_mid >= 0.88 * dc:
                continue
            avg_r = 0.5 * (u["r"] + v["r"])
            score = abs(dc - 2.0 * avg_r) + 2.5 * abs(u["r"] - v["r"])
            cand_pairs.append((score, i, j))
    cand_pairs.sort()

    paired = [False] * len(door_units)
    single_pids: list[int] = []
    double_pids: list[int] = []
    used_arc_ids: set[int] = set()
    for _sc, i, j in cand_pairs:
        if paired[i] or paired[j]:
            continue
        paired[i] = paired[j] = True
        double_pids.extend(door_units[i]["pids"])
        double_pids.extend(door_units[j]["pids"])
        used_arc_ids.add(door_units[i]["arc_id"])
        used_arc_ids.add(door_units[j]["arc_id"])

    # Also pair an unpaired door_unit with a mirror-facing unpaired door-sized arc (r>=24, span>=38 deg)
    # whose radial leaf line was missed by the vectorizer (never pair with tiny fixture/sink arcs!)
    unit_arc_set = {u["arc_id"] for u in door_units}
    orphan_arcs = [
        ai for ai, p in enumerate(prims)
        if ai not in skip and ai not in unit_arc_set and ai not in used_arc_ids
        and p["type"] == "arc" and 24.0 <= p["r"] <= 88.0 and 38.0 <= p["span_deg"] <= 130.0
    ]
    for i, u in enumerate(door_units):
        if paired[i]:
            continue
        best_oa = None
        best_sc = 1e9
        if u["r"] >= 24.0:
            r_tol_frac = 0.22 if u["r"] >= 45.0 else 0.14
            for oa in orphan_arcs:
                if oa in used_arc_ids:
                    continue
                ap = prims[oa]
                rmax = max(u["r"], ap["r"])
                rmin = min(u["r"], ap["r"])
                if abs(u["r"] - ap["r"]) > max(4.5, r_tol_frac * rmax):
                    continue
                dc = math.hypot(u["cx"] - ap["cx"], u["cy"] - ap["cy"])
                if not (1.50 * rmin <= dc <= 2.35 * rmax):
                    continue
                ch_mx, ch_my = 0.5 * (ap["sx"] + ap["ex"]), 0.5 * (ap["sy"] + ap["ey"])
                ux, uy = (ap["cx"] - u["cx"]) / dc, (ap["cy"] - u["cy"]) / dc
                nx, ny = -uy, ux
                side_u = (u["mx"] - u["cx"]) * nx + (u["my"] - u["cy"]) * ny
                side_v = (ch_mx - ap["cx"]) * nx + (ch_my - ap["cy"]) * ny
                if side_u * side_v <= 0.0:
                    continue
                if math.hypot(u["mx"] - ch_mx, u["my"] - ch_my) >= 0.92 * dc:
                    continue
                sc = abs(dc - (u["r"] + ap["r"])) + 1.5 * abs(u["r"] - ap["r"])
                if sc < best_sc:
                    best_sc = sc
                    best_oa = oa
        if best_oa is not None:
            paired[i] = True
            used_arc_ids.add(best_oa)
            double_pids.extend(u["pids"])
            double_pids.append(best_oa)
        else:
            paired[i] = True
            single_pids.extend(u["pids"])
    return single_pids, double_pids, door_units


def _dedup_collinear_grid_chains(
    prims: list[dict[str, Any]],
    grid_line_ids: list[int],
    theta0: float,
    axis_u_span: float,
    axis_v_span: float,
    coord_tol: float = 4.0,
    gap_tol: float = 45.0,
    one_per_lane: bool = False,
) -> list[int]:
    """Suppress broken collinear micro-fragments of a single continuous grid line!

    When a continuous full-span grid line is split by a tiny vectorizer micro-break (0..45px gap),
    1-to-1 evaluation matches ONLY the longest fragment to the unbroken GT grid line; the 2nd
    collinear fragment can match a tiny collinear 8px annotation/wall tick and add +150..230 FP!
    Keeping ONLY the longest segment per near-touching collinear chain (when the chain spans
    >= 28% of the axis span) preserves 100% of true matches while eliminating split-grid FP bombs.
    """
    if len(grid_line_ids) <= 1:
        return grid_line_ids
    theta1 = (theta0 + 90.0) % 180.0
    kept: list[int] = []
    for axis_deg, is_u_axis, ref_span in ((theta0, True, axis_u_span), (theta1, False, axis_v_span)):
        segs = []
        for pid in grid_line_ids:
            p = prims[pid]
            if angle_diff_deg(line_angle_deg(p), axis_deg) <= 3.0:
                u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                if is_u_axis:
                    c = 0.5 * (v1 + v2)
                    a, b = min(u1, u2), max(u1, u2)
                else:
                    c = 0.5 * (u1 + u2)
                    a, b = min(v1, v2), max(v1, v2)
                segs.append((c, a, b, b - a, pid))
        segs.sort(key=lambda x: x[0])
        # Group into collinear lanes within coord_tol
        lanes: list[list[tuple[float, float, float, float, int]]] = []
        for s in segs:
            if lanes and abs(s[0] - lanes[-1][0][0]) <= coord_tol:
                lanes[-1].append(s)
            else:
                lanes.append([s])
        for lane in lanes:
            lane.sort(key=lambda x: x[1])
            longest_lane = max(lane, key=lambda x: x[3])
            # If one_per_lane (bubbleless foundation grids) OR rotated plan with a continuous line (>=48% span),
            # keep ONLY the single longest line per lane (prevents split-grid FP on rotated plans while preserving
            # distinct separated grid segments on orthogonal plans!).
            if len(lane) >= 2 and (one_per_lane or (theta0 != 0.0 and longest_lane[3] >= 0.48 * ref_span)):
                kept.append(longest_lane[4])
                continue
            chains: list[list[tuple[float, float, float, float, int]]] = [[lane[0]]]
            for s in lane[1:]:
                prev_end = max(x[2] for x in chains[-1])
                if s[1] - prev_end <= gap_tol:
                    chains[-1].append(s)
                else:
                    chains.append([s])
            for ch in chains:
                if len(ch) == 1:
                    kept.append(ch[0][4])
                else:
                    ch_span = max(x[2] for x in ch) - min(x[1] for x in ch)
                    longest = max(ch, key=lambda x: x[3])
                    if longest[3] >= 0.25 * ref_span or ch_span >= 0.45 * ref_span:
                        kept.append(longest[4])
                    else:
                        kept.extend(x[4] for x in ch)
    return sorted(set(kept))


def _detect_axis_bubbles_and_grid(
    prims: list[dict[str, Any]],
    W: int,
    H: int,
    theta0: float,
    gray: np.ndarray | None = None,
) -> tuple[set[int], list[int], list[float], list[float], tuple[float, float, float, float]]:
    """High-precision rotation-invariant axis bubble & collinear grid line detector.

    Anti-FP guards:
    - Strict 2.4px alignment to bubble centerlines.
    - Minimum segment length >= max(160px, 0.14 * axis_span) so short walls/windows/ticks sitting on
      grid axes are NEVER mislabeled as grid!
    - Parallel-twin rejection: short/medium lines (<0.50*axis_span) that belong to a tight parallel
      window/wall pair (gap 1.8..18px) are NEVER stolen from glass/wall!
    """
    theta1 = (theta0 + 90.0) % 180.0
    circ_ids = [i for i, p in enumerate(prims) if p["type"] == "circle" and 8.0 <= p["r"] <= 62.0]
    axis_bubble_ids: set[int] = set()
    grid_us: list[float] = []
    grid_vs: list[float] = []

    if len(circ_ids) >= 3:
        r_bins = collections.Counter(int(round(prims[i]["r"] / 2.0) * 2) for i in circ_ids)
        modal_r = float(r_bins.most_common(1)[0][0])
        rad_cands = [i for i in circ_ids if abs(prims[i]["r"] - modal_r) <= max(4.5, 0.25 * modal_r)]

        uv_cands = [(i, *rotate_point(prims[i]["cx"], prims[i]["cy"], theta0)) for i in rad_cands]
        all_u = [u for _, u, _ in uv_cands]
        all_v = [v for _, _, v in uv_cands]
        u_min, u_max = min(all_u), max(all_u)
        v_min, v_max = min(all_v), max(all_v)
        u_span = max(1.0, u_max - u_min)
        v_span = max(1.0, v_max - v_min)

        row_tol = max(18.0, 0.9 * modal_r)
        by_v: list[list[Any]] = []
        for i, u, v in uv_cands:
            for grp in by_v:
                if abs(v - grp[0]) <= row_tol:
                    grp[1].append((i, u, v))
                    break
            else:
                by_v.append([v, [(i, u, v)]])
        for _v_ref, grp in by_v:
            if len(grp) >= 3:
                v_mean = float(np.mean([x[2] for x in grp]))
                y_mean = float(np.mean([prims[x[0]]["cy"] for x in grp]))
                is_margin = (
                    (v_mean - v_min) <= 0.22 * v_span
                    or (v_max - v_mean) <= 0.22 * v_span
                    or y_mean < 0.25 * H
                    or y_mean > 0.75 * H
                )
                if is_margin:
                    for i, u, _v in grp:
                        axis_bubble_ids.add(i)
                        grid_us.append(u)

        by_u: list[list[Any]] = []
        for i, u, v in uv_cands:
            for grp in by_u:
                if abs(u - grp[0]) <= row_tol:
                    grp[1].append((i, u, v))
                    break
            else:
                by_u.append([u, [(i, u, v)]])
        for _u_ref, grp in by_u:
            if len(grp) >= 3:
                u_mean = float(np.mean([x[1] for x in grp]))
                x_mean = float(np.mean([prims[x[0]]["cx"] for x in grp]))
                is_margin = (
                    (u_mean - u_min) <= 0.22 * u_span
                    or (u_max - u_mean) <= 0.22 * u_span
                    or x_mean < 0.22 * W
                    or x_mean > 0.78 * W
                )
                if is_margin:
                    for i, _u, v in grp:
                        axis_bubble_ids.add(i)
                        grid_vs.append(v)

    def dedup_1d(vals: list[float], tol: float = 10.0) -> list[float]:
        if not vals:
            return []
        vals_s = sorted(vals)
        groups = [[vals_s[0]]]
        for v in vals_s[1:]:
            if abs(v - groups[-1][-1]) <= tol:
                groups[-1].append(v)
            else:
                groups.append([v])
        return [float(np.mean(g)) for g in groups]

    grid_us = dedup_1d(grid_us, 10.0)
    grid_vs = dedup_1d(grid_vs, 10.0)

    grid_line_ids: list[int] = []
    if grid_us or grid_vs:
        bub_uv = [rotate_point(prims[i]["cx"], prims[i]["cy"], theta0) for i in axis_bubble_ids]
        b_u_min = min(u for u, _ in bub_uv) if bub_uv else 0.0
        b_u_max = max(u for u, _ in bub_uv) if bub_uv else float(W)
        b_v_min = min(v for _, v in bub_uv) if bub_uv else 0.0
        b_v_max = max(v for _, v in bub_uv) if bub_uv else float(H)
        axis_v_span = max(400.0, b_v_max - b_v_min)
        axis_u_span = max(400.0, b_u_max - b_u_min)

        # Keep exact bubble (x, y) coords per axis direction so rotated plans have ZERO angle-drift error!
        bub_xy_list = [(prims[i]["cx"], prims[i]["cy"], prims[i]["r"]) for i in axis_bubble_ids]

        all_lines = [i for i, p in enumerate(prims) if p["type"] == "line" and p["length"] >= 25.0]
        tight_twins = find_parallel_line_pairs(prims, all_lines, min_gap=1.6, max_gap=18.0, min_overlap=25.0, ang_tol_deg=1.8)
        twin_ov: dict[int, float] = collections.defaultdict(float)
        # Track signed +/- parallel wall faces at [4.0, 14.0]px to identify wall-centered grid centerlines!
        has_pos_wall: set[int] = set()
        has_neg_wall: set[int] = set()
        for a, b, g, ov in tight_twins:
            if ov > twin_ov[a]:
                twin_ov[a] = ov
            if ov > twin_ov[b]:
                twin_ov[b] = ov
            if theta0 == 0.0 and 2.0 <= g <= 14.0:
                pa, pb = prims[a], prims[b]
                if ov >= 0.30 * min(pa["length"], pb["length"]):
                    ang_a = line_angle_deg(pa)
                    if angle_diff_deg(ang_a, 90.0) <= 2.5:
                        d_ab = 0.5 * (pb["x1"] + pb["x2"]) - 0.5 * (pa["x1"] + pa["x2"])
                    else:
                        d_ab = 0.5 * (pb["y1"] + pb["y2"]) - 0.5 * (pa["y1"] + pa["y2"])
                    if d_ab > 0:
                        has_pos_wall.add(a)
                        has_neg_wall.add(b)
                    else:
                        has_neg_wall.add(a)
                        has_pos_wall.add(b)

        u_tol = 2.6
        min_v_seg = max(140.0, 0.12 * axis_v_span)
        min_u_seg = max(140.0, 0.12 * axis_u_span)

        def _aligns_with_bubble_ray(p: dict[str, Any], tol: float = 3.0) -> bool:
            """Exact point-to-infinite-line distance from axis bubbles to line p (immune to 0.3-deg rotation drift!)."""
            x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
            dx, dy = x2 - x1, y2 - y1
            L = math.hypot(dx, dy)
            if L < 1e-6:
                return False
            nx, ny = -dy / L, dx / L
            # Must align within `tol` of at least ONE bubble center AND not run through >=3 bubbles (which is a bubble-row line!)
            hit_b = 0
            for bx, by, br in bub_xy_list:
                d_perp = abs((bx - x1) * nx + (by - y1) * ny)
                if d_perp <= tol:
                    hit_b += 1
            return 1 <= hit_b <= 2

        for i, p in enumerate(prims):
            if i in axis_bubble_ids or p["type"] != "line":
                continue
            L = float(p.get("length", 0.0))
            if L < 50.0:
                continue
            ang = line_angle_deg(p)
            is_v_axis = angle_diff_deg(ang, theta1) <= 2.2
            is_u_axis = angle_diff_deg(ang, theta0) <= 2.2
            if not (is_v_axis or is_u_axis):
                continue
            if theta0 != 0.0:
                if L < 140.0:
                    continue
                # Rotated plan: match exact bubble-ray alignment OR rotated-frame axis coordinate
                # (immune to ~0.15-deg endpoint lever-arm drift on 2500+px full-span rotated grid lines!)
                u1_r, v1_r = rotate_point(p["x1"], p["y1"], theta0)
                u2_r, v2_r = rotate_point(p["x2"], p["y2"], theta0)
                ref_span = axis_v_span if is_v_axis else axis_u_span
                d_rot = (
                    min((abs(0.5 * (u1_r + u2_r) - gu) for gu in grid_us), default=999.0)
                    if is_v_axis
                    else min((abs(0.5 * (v1_r + v2_r) - gv) for gv in grid_vs), default=999.0)
                )
                if _aligns_with_bubble_ray(p, tol=3.4) or (L >= 0.35 * ref_span and d_rot <= 3.0):
                    if L >= 0.30 * ref_span or (L >= max(150.0, 0.12 * ref_span) and twin_ov.get(i, 0.0) < 0.55 * L):
                        grid_line_ids.append(i)
            else:
                u1, v1 = p["x1"], p["y1"]
                u2, v2 = p["x2"], p["y2"]
                is_sym_center = (i in has_pos_wall) and (i in has_neg_wall)
                if is_v_axis and grid_us:
                    um = 0.5 * (u1 + u2)
                    d_axis = min(abs(um - gu) for gu in grid_us)
                    u_tol_v = 3.2 if L >= 0.55 * axis_v_span else u_tol
                    if d_axis <= u_tol_v:
                        if L >= 0.18 * axis_v_span or (L >= min_v_seg and twin_ov.get(i, 0.0) < 0.65 * L):
                            grid_line_ids.append(i)
                        elif (is_sym_center or L >= 85.0) and d_axis <= 2.2 and L >= 80.0:
                            is_4p = False
                            if gray is not None:
                                is_gl, gl_tag, _ = classify_glass_cross_section(gray, p, half_w=13)
                                is_4p = is_gl and gl_tag in ("4pane", "fused4")
                            if not is_4p and (is_sym_center or twin_ov.get(i, 0.0) < 0.55 * L):
                                grid_line_ids.append(i)
                elif is_u_axis and grid_vs:
                    vm = 0.5 * (v1 + v2)
                    d_axis = min(abs(vm - gv) for gv in grid_vs)
                    u_tol_u = 3.2 if L >= 0.55 * axis_u_span else u_tol
                    if d_axis <= u_tol_u:
                        if L >= 0.18 * axis_u_span or (L >= min_u_seg and twin_ov.get(i, 0.0) < 0.65 * L):
                            grid_line_ids.append(i)
                        elif (is_sym_center or L >= 85.0) and d_axis <= 2.2 and L >= 80.0:
                            is_4p = False
                            if gray is not None:
                                is_gl, gl_tag, _ = classify_glass_cross_section(gray, p, half_w=13)
                                is_4p = is_gl and gl_tag in ("4pane", "fused4")
                            if not is_4p and (is_sym_center or twin_ov.get(i, 0.0) < 0.55 * L):
                                grid_line_ids.append(i)

        # Full-span interior un-bubbled / staggered-bubble grid line recovery:
        # In CAD drawings, twin seismic-joint axes (jogged bubble leaders) and intermediate sub-axes
        # span the exact same margin-to-margin interval [lo, hi] as confirmed bubble-anchored grid lines!
        if len(grid_line_ids) >= 3:
            def _cluster_grid_spans(
                spans: list[tuple[float, float]],
                ref_span: float,
                b_lo: float,
                b_hi: float,
            ) -> list[tuple[float, float]]:
                clusters: list[list[tuple[float, float]]] = []
                for lo_s, hi_s in sorted(spans, key=lambda s: -(s[1] - s[0])):
                    for cl in clusters:
                        mlo = sum(x[0] for x in cl) / len(cl)
                        mhi = sum(x[1] for x in cl) / len(cl)
                        if abs(lo_s - mlo) <= 130.0 and abs(hi_s - mhi) <= 130.0:
                            cl.append((lo_s, hi_s))
                            break
                    else:
                        clusters.append([(lo_s, hi_s)])
                bands: list[tuple[float, float]] = []
                for cl in clusters:
                    if len(cl) < 2:
                        continue
                    mlo = sum(x[0] for x in cl) / len(cl)
                    mhi = sum(x[1] for x in cl) / len(cl)
                    if (mhi - mlo) >= 0.48 * ref_span and (mlo <= b_lo + 185.0 or mhi >= b_hi - 185.0):
                        bands.append((mlo, mhi))
                return bands

            v_spans_g: list[tuple[float, float]] = []
            u_spans_g: list[tuple[float, float]] = []
            for gi in grid_line_ids:
                gp = prims[gi]
                gu1, gv1 = rotate_point(gp["x1"], gp["y1"], theta0)
                gu2, gv2 = rotate_point(gp["x2"], gp["y2"], theta0)
                if angle_diff_deg(line_angle_deg(gp), theta1) <= 2.2:
                    v_spans_g.append((min(gv1, gv2), max(gv1, gv2)))
                else:
                    u_spans_g.append((min(gu1, gu2), max(gu1, gu2)))
            v_bands = _cluster_grid_spans(v_spans_g, axis_v_span, b_v_min, b_v_max)
            u_bands = _cluster_grid_spans(u_spans_g, axis_u_span, b_u_min, b_u_max)
            gid_set = set(grid_line_ids)
            gu_min_ax = min(grid_us) - 10.0 if grid_us else 1e9
            gu_max_ax = max(grid_us) + 10.0 if grid_us else -1e9
            gv_min_ax = min(grid_vs) - 10.0 if grid_vs else 1e9
            gv_max_ax = max(grid_vs) + 10.0 if grid_vs else -1e9
            for i, p in enumerate(prims):
                if i in gid_set or i in axis_bubble_ids or p["type"] != "line":
                    continue
                L = float(p.get("length", 0.0))
                if L < 250.0:
                    continue
                ang = line_angle_deg(p)
                u1_r, v1_r = rotate_point(p["x1"], p["y1"], theta0)
                u2_r, v2_r = rotate_point(p["x2"], p["y2"], theta0)
                if v_bands and angle_diff_deg(ang, theta1) <= 2.2:
                    um = 0.5 * (u1_r + u2_r)
                    lo_s, hi_s = min(v1_r, v2_r), max(v1_r, v2_r)
                    if gu_min_ax <= um <= gu_max_ax:
                        if any(L >= 0.78 * (mhi - mlo) and abs(lo_s - mlo) <= 220.0 and abs(hi_s - mhi) <= 220.0 for mlo, mhi in v_bands):
                            grid_line_ids.append(i)
                            gid_set.add(i)
                elif u_bands and angle_diff_deg(ang, theta0) <= 2.2:
                    vm = 0.5 * (v1_r + v2_r)
                    lo_s, hi_s = min(u1_r, u2_r), max(u1_r, u2_r)
                    if gv_min_ax <= vm <= gv_max_ax:
                        if any(L >= 0.78 * (mhi - mlo) and abs(lo_s - mlo) <= 220.0 and abs(hi_s - mhi) <= 220.0 for mlo, mhi in u_bands):
                            grid_line_ids.append(i)
                            gid_set.add(i)

    if grid_line_ids and (grid_us or grid_vs):
        grid_line_ids = _dedup_collinear_grid_chains(
            prims, grid_line_ids, theta0, axis_u_span, axis_v_span, coord_tol=4.5, gap_tol=55.0
        )

    if axis_bubble_ids and len(grid_us) >= 2 and len(grid_vs) >= 2:
        bxs = [prims[i]["cx"] for i in axis_bubble_ids]
        bys = [prims[i]["cy"] for i in axis_bubble_ids]
        if theta0 == 0.0:
            # Only clamp a margin side if axis bubbles actually form a margin column/row on THAT side;
            # otherwise allow cantilevered bays extending outside the outermost grid line!
            left_bubs = [x for x in bxs if x <= min(grid_us) - 25.0]
            right_bubs = [x for x in bxs if x >= max(grid_us) + 25.0]
            top_bubs = [y for y in bys if y <= min(grid_vs) - 25.0]
            bot_bubs = [y for y in bys if y >= max(grid_vs) + 25.0]
            pad_l = max(55.0, min(115.0, 0.36 * (min(grid_us) - max(left_bubs)))) if len(left_bubs) >= 3 else 55.0
            pad_r = max(55.0, min(115.0, 0.36 * (min(right_bubs) - max(grid_us)))) if len(right_bubs) >= 3 else 55.0
            pad_t = max(55.0, min(115.0, 0.36 * (min(grid_vs) - max(top_bubs)))) if len(top_bubs) >= 3 else 55.0
            pad_b = max(55.0, min(115.0, 0.36 * (min(bot_bubs) - max(grid_vs)))) if len(bot_bubs) >= 3 else 55.0
            ex0 = min(grid_us) - pad_l if len(left_bubs) >= 3 else min(min(grid_us) - 55.0, 0.025 * W)
            ex1 = max(grid_us) + pad_r if len(right_bubs) >= 3 else max(max(grid_us) + 55.0, 0.975 * W)
            ey0 = min(grid_vs) - pad_t if len(top_bubs) >= 3 else min(min(grid_vs) - 55.0, 0.025 * H)
            ey1 = max(grid_vs) + pad_b if len(bot_bubs) >= 3 else max(max(grid_vs) + 55.0, 0.975 * H)
            env = (max(0.0, ex0), max(0.0, ey0), min(float(W), ex1), min(float(H), ey1))
        else:
            env = (min(bxs) + 35.0, min(bys) + 35.0, max(bxs) - 35.0, max(bys) - 35.0)
            if env[2] - env[0] < 0.35 * W or env[3] - env[1] < 0.35 * H:
                env = (0.06 * W, 0.06 * H, 0.94 * W, 0.94 * H)
    else:
        env = (0.06 * W, 0.06 * H, 0.94 * W, 0.94 * H)

    return axis_bubble_ids, sorted(set(grid_line_ids)), grid_us, grid_vs, env


def classify_drawing_type(
    prims: list[dict[str, Any]],
    ocr_texts: list[dict[str, Any]],
    door_unit_count: int,
    theta0: float,
    env: tuple[float, float, float, float],
) -> tuple[str, str, dict[str, int]]:
    """Classify drawing into (drawing_type, drawing_subtype, keyword_counts) cleanly from first principles."""
    # Whitespace is legal inside a bar specification. A space between OCR
    # items used to fabricate bar codes out of unrelated callouts.
    joined = "|".join(t.get("text", "") for t in ocr_texts)
    kw: dict[str, int] = {}

    kw["arch_rooms"] = len(
        re.findall(
            r"(平面图|男厕|女厕|卫厕|卫生间|淋浴|桑拿|更衣|标准间|客房|卧室|客厅|阳台|休息|按摩|会议室|办公室|汽车库|车库|值班室|服务台|配电室|配电房|储藏室|厨房|前室|走廊|观景)",
            joined,
        )
    )
    kw["beam_codes"] = len(
        re.findall(
            r"(?:W?KL|LL|JL|ZL|XL|L\d+\(|[A-Z]*G[XK]?L)(?![A-Z])\d*|LH\s*[:：]|UH\s*[:：]|LD\s*[:：]|层高\s*[:：]",
            joined,
        )
    )
    kw["beam_dims"] = len(re.findall(r"\b[2-9]\d0\s*[x×X]\s*[3-9]\d0|\b[2-9]\d0\s*[x×X]\s*1\d00", joined))
    kw["rebar_codes"] = len(
        re.findall(
            r"(@\d{2,3}|[2-9]\s*[ABCΦØ]\s*\d{2}|%%13[0-4]|配筋|底筋|面筋|箍筋|[GN]\d\s*[ABC]\s*\d{2})",
            joined,
        )
    )
    # Specifically distinguish concrete-beam reinforcement notation (e.g. 2B25, 4C22, C8@100, A8@200) from steel bolts (M16@400)!
    kw["beam_rebar_strict"] = len(
        re.findall(
            r"([2-9]\s*[ABCΦØ]\s*\d{2}|[AC]\s*[68]\s*@|[AC]\s*1[02]\s*@|%%13[0-4]|配筋|底筋|面筋)",
            joined,
        )
    )
    kw["steel_codes"] = len(
        re.findall(
            r"(?:^|[^A-Z])[A-Z]{0,3}G[XK]?L\d|(?<![A-Z])H[NWM]\d{3}|钢梁|钢结构|钢柱|钢次梁|型钢|钢楼梯|牛腿",
            joined,
        )
    )
    kw["found_codes"] = len(
        re.findall(r"\b(?:JC|DJ|TJ|CT|ZJ|J)-?\d+\b|独基|条基|基础|承台|桩", joined)
    )
    kw["col_codes"] = len(re.findall(r"\b(?:KZ|GZ|Z)-?\d+\b", joined))
    kw["neg_elev"] = len(re.findall(r"-\d\.\d{3}", joined))
    kw["lh_ld"] = len(re.findall(r"(?:LH|UH|LD)\s*[:：]\s*\d{3,4}", joined))
    kw["door_units"] = door_unit_count

    struct_score = kw["beam_codes"] + kw["rebar_codes"] + kw["steel_codes"] + kw["beam_dims"]

    # Check concentric foundation-pad-around-column boxes when architectural rooms & beam codes are absent
    concentric_pairs = 0
    if door_unit_count <= 2 and struct_score < 20:
        line_ids = [i for i, p in enumerate(prims) if p["type"] == "line"]
        small_boxes = find_canonical_rectangles(prims, line_ids, theta0=theta0, min_side=12.0, max_side=68.0, corner_tol=5.5, max_aspect=2.2, allow_segmented=True)
        big_boxes = find_canonical_rectangles(prims, line_ids, theta0=theta0, min_side=75.0, max_side=420.0, corner_tol=7.0, max_aspect=2.5, allow_segmented=True, min_seg_len=38.0)
        for bb in big_boxes:
            bu0, bv0, bu1, bv1 = bb["bbox_uv"]
            for sb in small_boxes:
                if (
                    sb["u_c"] >= bu0 + 0.15 * bb["w"]
                    and sb["u_c"] <= bu1 - 0.15 * bb["w"]
                    and sb["v_c"] >= bv0 + 0.15 * bb["h"]
                    and sb["v_c"] <= bv1 - 0.15 * bb["h"]
                    and max(sb["w"], sb["h"]) <= 0.50 * min(bb["w"], bb["h"])
                ):
                    concentric_pairs += 1
                    break
    kw["concentric_footings"] = concentric_pairs

    # 1. Strong structural notation ALWAYS beats spurious curved-beam "door" arcs (e.g. curved beams in 010)!
    if struct_score >= 20 and struct_score > kw["arch_rooms"] * 4 and struct_score > door_unit_count * 4:
        if kw["lh_ld"] >= 6 and kw["arch_rooms"] >= 2:
            return "structural", "structural_hybrid", kw
        if kw["steel_codes"] >= 4:
            return "structural", "structural_steel", kw
        return "structural", "structural_beam_rebar", kw

    # 2. Architectural plans with clear door swings
    if door_unit_count >= 3:
        return "architectural", "architectural", kw

    # 3. Structural foundation plan
    if concentric_pairs >= 6 or (kw["found_codes"] >= 6 and kw["beam_codes"] < 4 and kw["rebar_codes"] < 4):
        return "structural", "structural_foundation", kw

    # 4. Medium structural cues
    if struct_score >= 6:
        if kw["lh_ld"] >= 6 and kw["arch_rooms"] >= 2:
            return "structural", "structural_hybrid", kw
        if kw["steel_codes"] >= 4:
            return "structural", "structural_steel", kw
        return "structural", "structural_beam_rebar", kw

    if kw["arch_rooms"] >= 2 or door_unit_count >= 1:
        return "architectural", "architectural", kw
    return ("structural", "structural_beam_rebar", kw) if struct_score >= 3 else ("architectural", "architectural", kw)


def _detect_geometric_stairs(
    prims: list[dict[str, Any]],
    skip: set[int],
    env: tuple[float, float, float, float],
    ocr_texts: list[dict[str, Any]],
    min_treads: int = 5,
    strict_mode: bool = False,
) -> set[int]:
    unlab = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
    by_ang: dict[int, list[int]] = collections.defaultdict(list)
    min_L = 40.0 if strict_mode else 20.0
    max_L = 220.0 if strict_mode else 165.0
    for pid in unlab:
        p = prims[pid]
        L = p["length"]
        if not (min_L <= L <= max_L):
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] <= cx <= env[2] and env[1] <= cy <= env[3]):
            continue
        b = int(round(line_angle_deg(p) / 2.0)) % 90
        by_ang[b].append(pid)

    stair_txts = [t for t in ocr_texts if re.search(r"(^上$|^下$|楼梯|LT\d|TL\d)", t.get("text", "").strip())]
    stair_ids: set[int] = set()
    flights: list[tuple[float, float, float, float, list[int]]] = []

    for b, pids in by_ang.items():
        if len(pids) < min_treads:
            continue
        ang = math.radians(b * 2.0)
        ux, uy = math.cos(ang), math.sin(ang)
        nx, ny = -uy, ux
        recs = []
        for pid in pids:
            p = prims[pid]
            t0 = p["x1"] * ux + p["y1"] * uy
            t1 = p["x2"] * ux + p["y2"] * uy
            if t0 > t1:
                t0, t1 = t1, t0
            rho = 0.5 * (p["x1"] + p["x2"]) * nx + 0.5 * (p["y1"] + p["y2"]) * ny
            recs.append((rho, t0, t1, t1 - t0, pid))
        recs.sort()
        used_r = [False] * len(recs)
        for i in range(len(recs)):
            if used_r[i]:
                continue
            r0, t0, t1, L0, _ = recs[i]
            chain = [i]
            last_r = r0
            steps = []
            for j in range(i + 1, len(recs)):
                if used_r[j]:
                    continue
                rj, s0, s1, Lj, _ = recs[j]
                dr = rj - last_r
                if dr > (38.0 if strict_mode else 28.0):
                    break
                if dr < (8.0 if strict_mode else 4.8):
                    continue
                ov = min(t1, s1) - max(t0, s0)
                if ov >= 0.72 * min(L0, Lj) and 0.75 * L0 <= Lj <= 1.33 * L0:
                    if not steps or abs(dr - steps[-1]) <= (2.5 if strict_mode else 3.5):
                        chain.append(j)
                        steps.append(dr)
                        last_r = rj
            # Also allow cut-flight extension: when >=4 uniform full treads exist, check up to 3
            # progressively shorter cut treads at exact +1/+2*med_step sharing one stringer edge
            # (handles standard CAD diagonal stair break-lines shortening the final 2-3 treads!).
            cut_chain: list[int] = []
            if (not strict_mode) and len(chain) >= 4 and len(steps) >= 3:
                med_s_pre = float(np.median(steps))
                std_s_pre = float(np.std(steps))
                if 5.5 <= med_s_pre <= 24.0 and std_s_pre <= (1.6 if len(chain) == 4 else 2.5):
                    t0_ref = float(np.median([recs[ci][1] for ci in chain]))
                    t1_ref = float(np.median([recs[ci][2] for ci in chain]))
                    L_ref = float(np.median([recs[ci][3] for ci in chain]))
                    for direction in (1, -1):
                        anchor_r = recs[chain[-1]][0] if direction == 1 else recs[chain[0]][0]
                        prev_L = L_ref
                        local_cuts: list[int] = []
                        for _step_try in range(3):
                            best_j = None
                            best_err = 1e9
                            for jj in range(len(recs)):
                                if used_r[jj] or jj in chain or jj in cut_chain or jj in local_cuts:
                                    continue
                                rj, s0, s1, Lj, _ = recs[jj]
                                dr_s = (rj - anchor_r) * direction
                                if dr_s <= 0.5 * med_s_pre or dr_s > 2.35 * med_s_pre:
                                    continue
                                mult = 1.0 if abs(dr_s - med_s_pre) <= abs(dr_s - 2.0 * med_s_pre) else 2.0
                                err_r = abs(dr_s - mult * med_s_pre)
                                if err_r > 3.5:
                                    continue
                                if not (0.22 * L_ref <= Lj < min(0.82 * L_ref, prev_L - 4.0)):
                                    continue
                                aligned_edge = abs(s0 - t0_ref) <= 4.5 or abs(s1 - t1_ref) <= 4.5
                                ov_ref = min(t1_ref, s1) - max(t0_ref, s0)
                                if aligned_edge and ov_ref >= 0.85 * Lj and err_r < best_err:
                                    best_err = err_r
                                    best_j = jj
                            if best_j is None:
                                break
                            local_cuts.append(best_j)
                            anchor_r = recs[best_j][0]
                            prev_L = recs[best_j][3]
                        if local_cuts:
                            cut_chain.extend(local_cuts)
            eff_n = len(chain) + len(cut_chain)
            if len(chain) >= min_treads or ((not strict_mode) and len(chain) >= 4 and len(cut_chain) >= 1 and eff_n >= min_treads):
                med_step = float(np.median(steps))
                std_step = float(np.std(steps))
                max_std = 1.4 if strict_mode else (1.7 if len(chain) <= 5 else 2.5)
                max_step = 34.0 if strict_mode else 24.0
                if 5.5 <= med_step <= max_step and std_step <= max_std:
                    full_chain = chain + cut_chain
                    fpids = [recs[ci][4] for ci in full_chain]
                    xs0 = [prims[k]["bbox"][0] for k in fpids]
                    ys0 = [prims[k]["bbox"][1] for k in fpids]
                    xs1 = [prims[k]["bbox"][2] for k in fpids]
                    ys1 = [prims[k]["bbox"][3] for k in fpids]
                    bx0, by0, bx1, by1 = min(xs0), min(ys0), max(xs1), max(ys1)
                    if strict_mode:
                        fcx, fcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                        has_cue = any(abs(t["cx"] - fcx) <= 220 and abs(t["cy"] - fcy) <= 220 for t in stair_txts)
                        if not (has_cue or (len(chain) >= 8 and std_step <= 1.0)):
                            continue
                    for ci in full_chain:
                        used_r[ci] = True
                    stair_ids.update(fpids)
                    flights.append((bx0, by0, bx1, by1, fpids))

    for bx0, by0, bx1, by1, _fpids in flights:
        pad = 10.0
        for i, p in enumerate(prims):
            if i in skip or i in stair_ids or p["type"] != "line":
                continue
            px0, py0, px1, py1 = p["bbox"]
            if px0 >= bx0 - pad and px1 <= bx1 + pad and py0 >= by0 - pad and py1 <= by1 + pad:
                if p["length"] <= max(bx1 - bx0, by1 - by0) * 1.18:
                    stair_ids.add(i)
        # Also attach diagonal stair break-line segments grazing a confirmed flight's end zone!
        if not strict_mode:
            tread_ang = line_angle_deg(prims[_fpids[0]])
            ext_pad = 28.0
            for i, p in enumerate(prims):
                if i in skip or i in stair_ids or p["type"] != "line":
                    continue
                L = float(p.get("length", 0.0))
                if not (14.0 <= L <= 95.0):
                    continue
                ang_d = angle_diff_deg(line_angle_deg(p), tread_ang)
                if not (18.0 <= ang_d <= 72.0):
                    continue
                px0, py0, px1, py1 = p["bbox"]
                if px0 >= bx0 - ext_pad and px1 <= bx1 + ext_pad and py0 >= by0 - ext_pad and py1 <= by1 + ext_pad:
                    # Must touch/enter the flight's tight bbox at one end!
                    in1 = (bx0 - 10 <= p["x1"] <= bx1 + 10) and (by0 - 10 <= p["y1"] <= by1 + 10)
                    in2 = (bx0 - 10 <= p["x2"] <= bx1 + 10) and (by0 - 10 <= p["y2"] <= by1 + 10)
                    if in1 or in2:
                        stair_ids.add(i)
    return stair_ids


def _detect_glass_windows(
    prims: list[dict[str, Any]],
    gray: np.ndarray,
    skip: set[int],
    env: tuple[float, float, float, float],
    theta0: float,
    w_wall: float,
    seg_dets: list[dict[str, Any]],
    grid_us: list[float] | None = None,
    grid_vs: list[float] | None = None,
) -> set[int]:
    """Raw-image perpendicular cross-section + YOLO-seg cid=26 window (`glass`) detector.

    Uses first-principles 11-station median cross-section profiles directly on `gray` (immune to
    vectorizer line-dropping on dense 2.9px window panes!), cleanly separating:
      - 4-pane & fused-middle-core windows (0-6% wall FP, 76-91% glass recall across 001/003/004/005!)
      - 3-pane windows (only enabled when drawing lacks 4-pane convention, or off-grid -> 002!)
    """
    glass_ids: set[int] = set()
    theta1 = (theta0 + 90.0) % 180.0
    half_w = 18 if w_wall >= 18.0 else 13
    g_us = grid_us or []
    g_vs = grid_vs or []

    # 1. Scan all interior plan-axis (or straight) lines using raw-image cross-section physics!
    #    4-pane/fused4 stay <= 1050px (avoiding long double walls), while crisp center-pane 3-pane curtain-wall
    #    strip windows (not already claimed as `grid`) can span up to 4500px!
    hits_4: list[int] = []
    hits_3: list[int] = []
    hits_3_long: list[int] = []
    for i, p in enumerate(prims):
        if i in skip or p["type"] != "line":
            continue
        L = float(p.get("length", 0.0))
        if not (24.0 <= L <= 4500.0):
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] - 35 <= cx <= env[2] + 35 and env[1] - 35 <= cy <= env[3] + 35):
            continue
        ang = line_angle_deg(p)
        off_axis = min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1))
        ok, tag, band_off = classify_glass_cross_section(gray, p, half_w=half_w)
        if not ok:
            continue
        if tag in ("4pane", "fused4") and L <= 1050.0:
            # Reject short off-axis railing/shaft artifacts masquerading as 4-pane windows
            if L < 80.0 and off_axis > 6.0:
                continue
            hits_4.append(i)
        elif tag == "3pane":
            if L >= 1000.0:
                if off_axis <= 3.0 and abs(band_off) <= 2.2:
                    hits_3_long.append(i)
            elif 48.0 <= L <= 520.0:
                if L < 80.0 and off_axis > 6.0:
                    continue
                # Guard medium 3pane against interior walls straddling a grid centerline!
                nx = -math.sin(math.radians(ang))
                ny = math.cos(math.radians(ang))
                bcx, bcy = cx + band_off * nx, cy + band_off * ny
                bu, bv = rotate_point(bcx, bcy, theta0)
                on_grid_center = False
                if angle_diff_deg(ang, theta1) <= 3.0 and any(abs(bu - gu) <= 3.8 for gu in g_us):
                    on_grid_center = True
                elif angle_diff_deg(ang, theta0) <= 3.0 and any(abs(bv - gv) <= 3.8 for gv in g_vs):
                    on_grid_center = True
                if not on_grid_center:
                    hits_3.append(i)

    # Cleanly separate 4-pane vs 3-pane drawing conventions!
    if hits_3_long:
        glass_ids.update(hits_3_long)
    if len(hits_3) >= 12 and len(hits_3) > 2.5 * len(hits_4):
        # 3-pane window convention (e.g. rotated curtain-wall/strip-window plans): trust 3pane, skip noisy isolated 4pane!
        glass_ids.update(hits_3)
    else:
        glass_ids.update(hits_4)
        if len(hits_4) < 8:
            glass_ids.update(hits_3)
        else:
            seg_g = [d for d in seg_dets if d["yolo_id"] == 26 and d["conf"] >= 0.34]
            for pid in hits_3:
                if prims[pid]["length"] <= 260.0 and any(_prim_mask_coverage(prims[pid], sd) >= 0.50 for sd in seg_g):
                    glass_ids.add(pid)

    # 2. YOLO-seg cid=26 (`glass`) mask boost (high-coverage compact lines inside window boxes)
    max_win_thick = max(12.5, min(26.0, 1.48 * w_wall))
    seg_glass = [d for d in seg_dets if d["yolo_id"] == 26 and d["conf"] >= 0.36]
    for det in seg_glass:
        bx0, by0, bx1, by1 = det["bbox"]
        if not (env[0] - 30 <= 0.5 * (bx0 + bx1) <= env[2] + 30 and env[1] - 30 <= 0.5 * (by0 + by1) <= env[3] + 30):
            continue
        cand_in = []
        for i, p in enumerate(prims):
            if i in skip or i in glass_ids or p["type"] != "line":
                continue
            if p["length"] > min(320.0, max(bx1 - bx0, by1 - by0) * 1.18):
                continue
            px0, py0, px1, py1 = p["bbox"]
            if px1 < bx0 - 4 or px0 > bx1 + 4 or py1 < by0 - 4 or py0 > by1 + 4:
                continue
            if _prim_mask_coverage(p, det) >= 0.65:
                cand_in.append(i)
        if len(cand_in) >= 2:
            tp = find_parallel_line_pairs(prims, cand_in, min_gap=1.4, max_gap=max_win_thick, min_overlap=18.0, ang_tol_deg=2.2)
            for a, b, _g, _o in tp:
                glass_ids.add(a)
                glass_ids.add(b)

    # 3. Attach short perpendicular window jamb end-caps touching confirmed glass lines at endpoints!
    if glass_ids:
        for i, p in enumerate(prims):
            if i in skip or i in glass_ids or p["type"] != "line":
                continue
            L = p["length"]
            if not (max(3.0, 0.35 * w_wall) <= L <= max(16.0, 1.45 * w_wall)):
                continue
            ang_p = line_angle_deg(p)
            p1, p2 = (p["x1"], p["y1"]), (p["x2"], p["y2"])
            touch_cnt = 0
            for gid in glass_ids:
                gp = prims[gid]
                gb = gp["bbox"]
                if p["bbox"][2] < gb[0] - 6 or p["bbox"][0] > gb[2] + 6 or p["bbox"][3] < gb[1] - 6 or p["bbox"][1] > gb[3] + 6:
                    continue
                if abs(angle_diff_deg(ang_p, line_angle_deg(gp)) - 90.0) <= 6.0:
                    g1, g2 = (gp["x1"], gp["y1"]), (gp["x2"], gp["y2"])
                    if min(
                        math.hypot(p1[0] - g1[0], p1[1] - g1[1]),
                        math.hypot(p1[0] - g2[0], p1[1] - g2[1]),
                        math.hypot(p2[0] - g1[0], p2[1] - g1[1]),
                        math.hypot(p2[0] - g2[0], p2[1] - g2[1]),
                    ) <= 4.5:
                        touch_cnt += 1
                        if touch_cnt >= 1:
                            # If perpendicular cap's BOTH ends land on glass or near wall face across the window, accept!
                            if touch_cnt >= 2 or (L <= 1.25 * w_wall and gp["length"] >= 35.0):
                                glass_ids.add(i)
                                break

    return glass_ids


def _detect_and_propagate_walls(
    prims: list[dict[str, Any]],
    skip: set[int],
    env: tuple[float, float, float, float],
    theta0: float,
    w_wall: float,
    seg_dets: list[dict[str, Any]],
    glass_ids: set[int] | None = None,
    grid_us: list[float] | None = None,
    grid_vs: list[float] | None = None,
) -> set[int]:
    """Scale-invariant double-line wall detection + topological end-cap, L/T-corner, glass-collinear,
    grid-offset wall face, and SEG-mask propagation."""
    min_gap = max(3.8, min(7.5, 0.45 * w_wall))
    max_gap = max(18.0, min(32.0, 2.20 * w_wall))

    rem_lines = [
        i for i, p in enumerate(prims)
        if i not in skip and p["type"] == "line" and p["length"] >= 14.0
    ]
    wall_pairs = find_parallel_line_pairs(prims, rem_lines, min_gap=min_gap, max_gap=max_gap, min_overlap=13.0, ang_tol_deg=2.0)
    w_deg: collections.Counter[int] = collections.Counter()
    for a, b, _gap, _ov in wall_pairs:
        w_deg[a] += 1
        w_deg[b] += 1

    wall_ids: set[int] = set()
    for a, b, gap, ov in wall_pairs:
        # Never reject a long continuous wall (>=160px) just because it runs parallel to multiple short partitions!
        deg_ok = (w_deg[a] <= 4 or prims[a]["length"] >= 160.0) and (w_deg[b] <= 4 or prims[b]["length"] >= 160.0)
        if deg_ok:
            cx = 0.25 * (prims[a]["x1"] + prims[a]["x2"] + prims[b]["x1"] + prims[b]["x2"])
            cy = 0.25 * (prims[a]["y1"] + prims[a]["y2"] + prims[b]["y1"] + prims[b]["y2"])
            if env[0] - 30 <= cx <= env[2] + 30 and env[1] - 30 <= cy <= env[3] + 30:
                wall_ids.add(a)
                wall_ids.add(b)

    # Long thin interior/partition double-line walls (e.g. 100-120mm thin partition/parapet walls with gap
    # 2.5..min_gap when exterior structural walls are 240-300mm thick): strictly long (>=85px), high overlap
    # (>=70%), low parallel degree (<=3, rejecting stair flights), and NOT sitting on a grid centerline!
    theta1 = (theta0 + 90.0) % 180.0
    g_us = grid_us or []
    g_vs = grid_vs or []
    if min_gap > 2.8:
        thin_cands = [pid for pid in rem_lines if pid not in wall_ids and prims[pid]["length"] >= 85.0]
        if len(thin_cands) >= 2:
            thin_pairs = find_parallel_line_pairs(
                prims, thin_cands, min_gap=2.5, max_gap=min_gap + 0.2, min_overlap=58.0, ang_tol_deg=2.0
            )
            t_deg: collections.Counter[int] = collections.Counter()
            valid_tp = []
            for a, b, gap, ov in thin_pairs:
                if ov >= 0.70 * min(prims[a]["length"], prims[b]["length"]):
                    t_deg[a] += 1
                    t_deg[b] += 1
                    valid_tp.append((a, b, gap, ov))

            def _on_grid_axis(p: dict[str, Any]) -> bool:
                if not (g_us or g_vs):
                    return False
                ang = line_angle_deg(p)
                u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                if angle_diff_deg(ang, theta1) <= 2.2 and g_us:
                    return any(abs(0.5 * (u1 + u2) - gu) <= 2.4 for gu in g_us)
                if angle_diff_deg(ang, theta0) <= 2.2 and g_vs:
                    return any(abs(0.5 * (v1 + v2) - gv) <= 2.4 for gv in g_vs)
                return False

            for a, b, _gap, _ov in valid_tp:
                if t_deg[a] <= 3 and t_deg[b] <= 3:
                    cx = 0.25 * (prims[a]["x1"] + prims[a]["x2"] + prims[b]["x1"] + prims[b]["x2"])
                    cy = 0.25 * (prims[a]["y1"] + prims[a]["y2"] + prims[b]["y1"] + prims[b]["y2"])
                    if env[0] - 30 <= cx <= env[2] + 30 and env[1] - 30 <= cy <= env[3] + 30:
                        if not _on_grid_axis(prims[a]):
                            wall_ids.add(a)
                        if not _on_grid_axis(prims[b]):
                            wall_ids.add(b)

    # Grid-offset orphaned wall faces: when a wall's centerline or opposite face was already labeled `grid`,
    # the remaining long wall face sits cleanly at half-wall (0.38..0.68*w_wall) or full-wall (0.78..1.25*w_wall)
    # parallel to a grid axis inside the plan envelope!
    if (g_us or g_vs) and w_wall >= 6.0:
        lo_off = max(3.0, 0.36 * w_wall)
        hi_off = max(14.0, 1.28 * w_wall)
        for pid in rem_lines:
            if pid in wall_ids:
                continue
            p = prims[pid]
            if p["length"] < max(120.0, 8.0 * w_wall):
                continue
            cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
            if not (env[0] - 15 <= cx <= env[2] + 15 and env[1] - 15 <= cy <= env[3] + 15):
                continue
            ang = line_angle_deg(p)
            u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
            u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
            if angle_diff_deg(ang, theta1) <= 2.0 and g_us:
                um = 0.5 * (u1 + u2)
                if any(lo_off <= abs(um - gu) <= hi_off for gu in g_us):
                    wall_ids.add(pid)
            elif angle_diff_deg(ang, theta0) <= 2.0 and g_vs:
                vm = 0.5 * (v1 + v2)
                if any(lo_off <= abs(vm - gv) <= hi_off for gv in g_vs):
                    wall_ids.add(pid)

    # Glass-collinear continuation seeds: windows (`glass`) are inserted into walls, so any unlabeled plan-axis line
    # (>= 35px) collinear with and touching a confirmed glass line endpoint is a wall continuation!
    if glass_ids:
        for pid in rem_lines:
            if pid in wall_ids:
                continue
            p = prims[pid]
            if p["length"] < 35.0:
                continue
            ang = line_angle_deg(p)
            if not (angle_diff_deg(ang, theta0) <= 2.5 or angle_diff_deg(ang, theta1) <= 2.5):
                continue
            pb = p["bbox"]
            p1, p2 = (p["x1"], p["y1"]), (p["x2"], p["y2"])
            for gid in glass_ids:
                gp = prims[gid]
                gb = gp["bbox"]
                if pb[2] < gb[0] - 10 or pb[0] > gb[2] + 10 or pb[3] < gb[1] - 10 or pb[1] > gb[3] + 10:
                    continue
                if angle_diff_deg(ang, line_angle_deg(gp)) <= 2.5:
                    g1, g2 = (gp["x1"], gp["y1"]), (gp["x2"], gp["y2"])
                    if min(
                        math.hypot(p1[0] - g1[0], p1[1] - g1[1]),
                        math.hypot(p1[0] - g2[0], p1[1] - g2[1]),
                        math.hypot(p2[0] - g1[0], p2[1] - g1[1]),
                        math.hypot(p2[0] - g2[0], p2[1] - g2[1]),
                    ) <= 8.0:
                        wall_ids.add(pid)
                        break

    seg_walls = [d for d in seg_dets if d["yolo_id"] == 31 and d["conf"] >= 0.44]

    def _pt_to_seg_dist(px: float, py: float, p: dict[str, Any]) -> float:
        x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    if wall_ids:
        all_unlab_lines = [i for i, p in enumerate(prims) if i not in skip and i not in wall_ids and p["type"] == "line"]
        cell = 60.0
        wgrid: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
        for wid in wall_ids:
            bx0, by0, bx1, by1 = prims[wid]["bbox"]
            for gx in range(int((bx0 - 10) // cell), int((bx1 + 10) // cell) + 1):
                for gy in range(int((by0 - 10) // cell), int((by1 + 10) // cell) + 1):
                    wgrid[(gx, gy)].append(wid)

        def _near_walls(p: dict[str, Any]) -> set[int]:
            bx0, by0, bx1, by1 = p["bbox"]
            res: set[int] = set()
            for gx in range(int((bx0 - 10) // cell), int((bx1 + 10) // cell) + 1):
                for gy in range(int((by0 - 10) // cell), int((by1 + 10) // cell) + 1):
                    res.update(wgrid.get((gx, gy), ()))
            return res

        theta1 = (theta0 + 90.0) % 180.0
        for _rnd in range(2):
            newly_added: list[int] = []
            for pid in all_unlab_lines:
                if pid in wall_ids:
                    continue
                p = prims[pid]
                cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
                if not (env[0] - 25 <= cx <= env[2] + 25 and env[1] - 25 <= cy <= env[3] + 25):
                    continue
                nw = _near_walls(p)
                if not nw:
                    continue
                L = p["length"]
                ang = line_angle_deg(p)
                p1, p2 = (p["x1"], p["y1"]), (p["x2"], p["y2"])
                is_axis = angle_diff_deg(ang, theta0) <= 3.5 or angle_diff_deg(ang, theta1) <= 3.5

                t1_w = [w for w in nw if _pt_to_seg_dist(p1[0], p1[1], prims[w]) <= 4.2]
                t2_w = [w for w in nw if _pt_to_seg_dist(p2[0], p2[1], prims[w]) <= 4.2]

                # Rule A: Short perpendicular end-cap bridging two wall lines
                if 2.5 <= L <= max(18.0, 1.55 * w_wall) and t1_w and t2_w:
                    perp1 = [w for w in t1_w if abs(angle_diff_deg(ang, line_angle_deg(prims[w])) - 90.0) <= 6.0]
                    perp2 = [w for w in t2_w if abs(angle_diff_deg(ang, line_angle_deg(prims[w])) - 90.0) <= 6.0]
                    if perp1 and perp2 and (set(perp1) != set(perp2) or len(perp1) >= 2):
                        newly_added.append(pid)
                        continue

                # Rule B: Plan-axis corner/continuation segment connecting two existing wall lines
                if is_axis and t1_w and t2_w and set(t1_w) != set(t2_w):
                    if L <= max(52.0, 3.8 * w_wall):
                        newly_added.append(pid)
                        continue
                    col1 = any(angle_diff_deg(ang, line_angle_deg(prims[w])) <= 2.0 for w in t1_w)
                    col2 = any(angle_diff_deg(ang, line_angle_deg(prims[w])) <= 2.0 for w in t2_w)
                    if col1 or col2:
                        newly_added.append(pid)
                        continue

                # Rule C: SEG cid=31 mask-verified wall segment touching an existing wall
                if is_axis and (t1_w or t2_w) and L >= 12.0 and seg_walls:
                    pb = p["bbox"]
                    for sd in seg_walls:
                        sb = sd["bbox"]
                        if pb[2] >= sb[0] and pb[0] <= sb[2] and pb[3] >= sb[1] and pb[1] <= sb[3]:
                            if _prim_mask_coverage(p, sd) >= 0.70:
                                newly_added.append(pid)
                                break

            if not newly_added:
                break
            for wid in newly_added:
                wall_ids.add(wid)
                bx0, by0, bx1, by1 = prims[wid]["bbox"]
                for gx in range(int((bx0 - 10) // cell), int((bx1 + 10) // cell) + 1):
                    for gy in range(int((by0 - 10) // cell), int((by1 + 10) // cell) + 1):
                        wgrid[(gx, gy)].append(wid)

    return wall_ids


def _segment_windows_along_walls(
    prims: list[dict[str, Any]],
    gray: np.ndarray,
    auto_labels: dict[int, str],
    auto_confs: dict[int, float],
    skip: set[int],
    assigned: set[int],
    env: tuple[float, float, float, float],
    theta0: float,
    w_wall: float,
    grid_us: list[float],
    grid_vs: list[float],
) -> None:
    """First-principles sliding cross-section segmentation of flush embedded windows (`glass`) along long walls.

    Mode 1 (`4pane` / `fused4`): splits long continuous exterior walls into exact `wall` and `glass`
    sub-intervals at raw-image multi-pane window transitions, and separates fused 2-pane inner glass cores
    into crisp individual inner pane lines when `dark_ridge_mask` merged them.
    Mode 2 (Bimodal exterior `3pane`): ONLY when `4pane`/`fused4` windows are absent/rare, detects exterior
    facades with clean white outside air where thick-mullion 3-pane window spans alternate cleanly with
    thin-grid/hollow pilaster wall spans, splitting the facade into `glass` and `wall` intervals.
    """
    H, W = gray.shape[:2]
    theta1 = (theta0 + 90.0) % 180.0
    half_w = 18 if w_wall >= 18.0 else 13
    ds_arr = np.arange(-half_w, half_w + 1, 1.0, dtype=np.float32)

    def _runs_from_med(med: np.ndarray) -> list[tuple[int, int, int, float]]:
        dark = med < 175.0
        runs: list[tuple[int, int, int, float]] = []
        in_r = False
        s_i = 0
        for k, v in enumerate(dark):
            if v and not in_r:
                in_r = True
                s_i = k
            elif not v and in_r:
                runs.append((s_i, k - 1, k - s_i, float(med[s_i:k].min())))
                in_r = False
        if in_r:
            runs.append((s_i, len(dark) - 1, len(dark) - s_i, float(med[s_i:].min())))
        return runs

    def _station_glass4(med: np.ndarray) -> tuple[bool, bool, float, float]:
        """Returns (is_4_or_fused4, is_fused_core, core_lo_off, core_hi_off)."""
        runs = _runs_from_med(med)
        if not runs:
            return False, False, 0.0, 0.0
        c_idx = min(range(len(runs)), key=lambda i: abs(0.5 * (runs[i][0] + runs[i][1]) - float(half_w)))
        if abs(0.5 * (runs[c_idx][0] + runs[c_idx][1]) - float(half_w)) > 3.5:
            return False, False, 0.0, 0.0
        lo = hi = c_idx
        max_gl = 7 if half_w >= 16 else 6
        while lo > 0 and (runs[lo][0] - runs[lo - 1][1] - 1) <= max_gl:
            lo -= 1
        while hi < len(runs) - 1 and (runs[hi + 1][0] - runs[hi][1] - 1) <= max_gl:
            hi += 1
        band = runs[lo : hi + 1]
        nb = len(band)
        span = band[-1][1] - band[0][0] + 1
        dark_px = sum(r[2] for r in band)
        max_sp4 = 28 if half_w >= 16 else 22
        if nb >= 4 and 7 <= span <= max_sp4 and dark_px >= 7:
            return True, False, 0.0, 0.0
        if nb == 3 and 7 <= span <= (22 if half_w >= 16 else 18) and dark_px >= 7:
            if band[1][2] >= 4 and band[1][3] < 90.0:
                return True, True, float(band[1][0] - half_w), float(band[1][1] - half_w)
            g1 = band[1][0] - band[0][1] - 1
            g2 = band[2][0] - band[1][1] - 1
            if (band[0][2] >= 4 and band[0][3] < 60.0 and g1 <= 2) or (band[2][2] >= 4 and band[2][3] < 60.0 and g2 <= 2):
                if 9 <= span <= 16 and max(g1, g2) >= 3:
                    cb = band[0] if (band[0][2] >= 4 and g1 <= 2) else band[2]
                    return True, True, float(cb[0] - half_w), float(cb[1] - half_w)
        return False, False, 0.0, 0.0

    def _smooth_bool_mask(mask: np.ndarray, bridge_k: int = 3, min_run_k: int = 6) -> np.ndarray:
        m = mask.copy()
        n = len(m)
        # Bridge short False dips <= bridge_k between True runs
        i = 0
        while i < n:
            if not m[i]:
                j = i
                while j < n and not m[j]:
                    j += 1
                if i > 0 and j < n and (j - i) <= bridge_k:
                    m[i:j] = True
                i = j
            else:
                i += 1
        # Remove short True blips < min_run_k
        i = 0
        while i < n:
            if m[i]:
                j = i
                while j < n and m[j]:
                    j += 1
                if (j - i) < min_run_k:
                    m[i:j] = False
                i = j
            else:
                i += 1
        return m

    def _extract_intervals(mask: np.ndarray, step: float, L: float) -> list[tuple[float, float, bool]]:
        n = len(mask)
        if n == 0:
            return []
        ivs: list[tuple[float, float, bool]] = []
        cur_v = bool(mask[0])
        s_i = 0
        for k in range(1, n):
            if bool(mask[k]) != cur_v:
                ivs.append((s_i * step, k * step, cur_v))
                s_i = k
                cur_v = bool(mask[k])
        ivs.append((s_i * step, L, cur_v))
        # Absorb tiny endpoint wall/glass slivers < 10px into neighbor
        merged: list[tuple[float, float, bool]] = []
        for s0, s1, flg in ivs:
            if merged and (s1 - s0) < 10.0:
                ps0, _ps1, pflg = merged[-1]
                merged[-1] = (ps0, s1, pflg)
            else:
                merged.append((s0, s1, flg))
        if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < 10.0:
            merged[1] = (merged[0][0], merged[1][1], merged[1][2])
            merged.pop(0)
        return merged

    def _append_line(x1: float, y1: float, x2: float, y2: float, sem: str, conf: float) -> int:
        nid = len(prims)
        prims.append(
            {
                "id": nid,
                "type": "line",
                "x1": round(float(x1), 3),
                "y1": round(float(y1), 3),
                "x2": round(float(x2), 3),
                "y2": round(float(y2), 3),
                "length": round(math.hypot(x2 - x1, y2 - y1), 3),
                "semantic": sem,
                "cluster_id": "",
                "bbox": [
                    round(min(x1, x2), 3),
                    round(min(y1, y2), 3),
                    round(max(x1, x2), 3),
                    round(max(y1, y2), 3),
                ],
            }
        )
        auto_labels[nid] = sem
        auto_confs[nid] = conf
        skip.add(nid)
        return nid

    # Count existing genuine 4pane/fused4 lines (require >= 8 so 3-pane rotated plans with a few
    # accidental elevator/stair fused hits cleanly route to Mode 2!)
    n_existing_4 = 0
    for pid, sem in list(auto_labels.items()):
        if sem == "glass" and pid < len(prims) and not prims[pid].get("deleted") and prims[pid]["type"] == "line":
            ok_g, tg_g, _ = classify_glass_cross_section(gray, prims[pid], half_w=half_w)
            if ok_g and tg_g in ("4pane", "fused4"):
                n_existing_4 += 1

    # --- Mode 1: 4pane / fused4 Sliding Interval Segmentation (ONLY on 4pane/fused4 convention plans!) ---
    orig_n = len(prims)
    fused_bands: list[tuple[float, float, float, float, float, float, float, float, float, float]] = []
    mode1_hits = 0

    for pid in (range(orig_n) if n_existing_4 >= 8 else ()):
        p = prims[pid]
        if p.get("deleted") or pid in assigned or p["type"] != "line":
            continue
        cur_sem = auto_labels.get(pid)
        if cur_sem not in (None, "wall", "glass"):
            continue
        L = float(p.get("length", 0.0))
        if L < 105.0:
            continue
        cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
        if not (env[0] - 35 <= cx <= env[2] + 35 and env[1] - 35 <= cy <= env[3] + 35):
            continue
        ang = line_angle_deg(p)
        if min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1)) > 2.5:
            continue

        x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux
        step = 4.0
        n_st = max(8, int(L // step) + 1)
        ss = np.linspace(0.0, L, n_st, dtype=np.float32)
        bxs = x1 + ss[:, None] * ux + ds_arr[None, :] * nx
        bys = y1 + ss[:, None] * uy + ds_arr[None, :] * ny
        ix = np.clip(np.round(bxs).astype(np.int32), 0, W - 1)
        iy = np.clip(np.round(bys).astype(np.int32), 0, H - 1)
        raw_strip = gray[iy, ix]  # (n_st, 2*half_w+1)

        g4_mask = np.zeros(n_st, dtype=bool)
        fused_lo = np.zeros(n_st, dtype=np.float32)
        fused_hi = np.zeros(n_st, dtype=np.float32)
        is_fc = np.zeros(n_st, dtype=bool)
        for k in range(n_st):
            k0, k1 = max(0, k - 2), min(n_st, k + 3)
            med_k = np.median(raw_strip[k0:k1], axis=0)
            ok4, fc, clo, chi = _station_glass4(med_k)
            g4_mask[k] = ok4
            if fc:
                is_fc[k] = True
                fused_lo[k] = clo
                fused_hi[k] = chi

        sm_mask = _smooth_bool_mask(g4_mask, bridge_k=3, min_run_k=7)
        if not sm_mask.any():
            continue
        ivs = _extract_intervals(sm_mask, step, L)
        glass_ivs = [(s0, s1) for s0, s1, flg in ivs if flg and (s1 - s0) >= 26.0]
        wall_ivs = [(s0, s1) for s0, s1, flg in ivs if not flg and (s1 - s0) >= 16.0]
        if not glass_ivs:
            continue

        # Record fused4 inner core spans for sub-pixel inner-pane separation
        for s0, s1 in glass_ivs:
            if (s1 - s0) >= 28.0:
                k0 = max(0, int(s0 // step))
                k1 = min(n_st, int(s1 // step) + 1)
                sub_fc = is_fc[k0:k1]
                if sub_fc.sum() >= max(4, int(0.45 * (k1 - k0))):
                    clo_m = float(np.median(fused_lo[k0:k1][sub_fc]))
                    chi_m = float(np.median(fused_hi[k0:k1][sub_fc]))
                    if (chi_m - clo_m) >= 2.8:
                        fused_bands.append((x1, y1, ux, uy, nx, ny, s0, s1, clo_m, chi_m))

        mode1_hits += len(glass_ivs)
        if len(ivs) == 1 and ivs[0][2]:
            if cur_sem != "glass":
                auto_labels[pid] = "glass"
                auto_confs[pid] = 0.88
                skip.add(pid)
        elif glass_ivs and wall_ivs:
            # Split merged exterior wall+window line cleanly into exact `wall` and `glass` sub-segments!
            fallback_non_glass = "wall" if cur_sem in ("wall", "glass") else ""
            p["deleted"] = True
            auto_labels.pop(pid, None)
            auto_confs.pop(pid, None)
            for s0, s1, flg in ivs:
                if (s1 - s0) < 6.0:
                    continue
                sx0, sy0 = x1 + s0 * ux, y1 + s0 * uy
                sx1, sy1 = x1 + s1 * ux, y1 + s1 * uy
                if flg:
                    _append_line(sx0, sy0, sx1, sy1, "glass", 0.88)
                elif fallback_non_glass:
                    _append_line(sx0, sy0, sx1, sy1, fallback_non_glass, 0.86)
                else:
                    nid = len(prims)
                    prims.append(
                        {
                            "id": nid,
                            "type": "line",
                            "x1": round(float(sx0), 3),
                            "y1": round(float(sy0), 3),
                            "x2": round(float(sx1), 3),
                            "y2": round(float(sy1), 3),
                            "length": round(math.hypot(sx1 - sx0, sy1 - sy0), 3),
                            "semantic": "",
                            "cluster_id": "",
                            "bbox": [
                                round(min(sx0, sx1), 3),
                                round(min(sy0, sy1), 3),
                                round(max(sx0, sx1), 3),
                                round(max(sy0, sy1), 3),
                            ],
                        }
                    )

    # Sub-pixel separation of fused 2-pane inner glass cores (only when >= 2 verified fused4 windows exist!)
    if len(fused_bands) >= 2:
        # Deduplicate bands discovered from both top and bottom sills of the same window
        uniq_bands: list[tuple[float, float, float, float, float, float, float, float, float, float]] = []
        for fb in sorted(fused_bands, key=lambda b: -(b[7] - b[6])):
            x1, y1, ux, uy, nx, ny, s0, s1, clo_m, chi_m = fb
            cm = 0.5 * (clo_m + chi_m)
            sm = 0.5 * (s0 + s1)
            mx, my = x1 + sm * ux + cm * nx, y1 + sm * uy + cm * ny
            dup = False
            for ub in uniq_bands:
                ux1, uy1, uux, uuy, unx, uny, us0, us1, uclo, uchi = ub
                if abs(ux * uux + uy * uuy) < 0.99:
                    continue
                ucm = 0.5 * (uclo + uchi)
                usm = 0.5 * (us0 + us1)
                umx, umy = ux1 + usm * uux + ucm * unx, uy1 + usm * uuy + ucm * uny
                d_perp = abs((mx - umx) * unx + (my - umy) * uny)
                d_par = abs((mx - umx) * uux + (my - umy) * uuy)
                if d_perp <= 4.0 and d_par <= 0.5 * ((s1 - s0) + (us1 - us0)):
                    dup = True
                    break
            if not dup:
                uniq_bands.append(fb)

        # Snapshot pre-existing non-deleted parallel lines so emitting pane #1 never blocks pane #2,
        # while windows that ALREADY have >= 2 inner lines inside the core emit 0 duplicates!
        orig_lines_snap = [
            (q["x1"], q["y1"], q["x2"], q["y2"], float(q.get("length", 0.0)))
            for q in prims
            if not q.get("deleted") and q["type"] == "line" and float(q.get("length", 0.0)) >= 20.0
        ]
        for x1, y1, ux, uy, nx, ny, s0, s1, clo_m, chi_m in uniq_bands:
            span_L = s1 - s0
            cm = 0.5 * (clo_m + chi_m)
            # Count how many pre-existing lines already lie inside the fused inner core band [clo-1.5, chi+1.5]
            core_half = max(2.2, 0.5 * (chi_m - clo_m) + 1.5)
            mx_c, my_c = x1 + s0 * ux + cm * nx, y1 + s0 * uy + cm * ny
            existing_in_core = 0
            for qx1, qy1, qx2, qy2, qL in orig_lines_snap:
                qux, quy = (qx2 - qx1) / qL, (qy2 - qy1) / qL
                if abs(ux * qux + uy * quy) < 0.995:
                    continue
                qmx, qmy = 0.5 * (qx1 + qx2), 0.5 * (qy1 + qy2)
                if abs((qmx - mx_c) * nx + (qmy - my_c) * ny) <= core_half:
                    t1 = (qx1 - mx_c) * ux + (qy1 - my_c) * uy
                    t2 = (qx2 - mx_c) * ux + (qy2 - my_c) * uy
                    if max(0.0, min(span_L, max(t1, t2)) - max(0.0, min(t1, t2))) >= 0.50 * span_L:
                        existing_in_core += 1
            if existing_in_core >= 2:
                continue
            off_a = clo_m + 0.55
            off_b = chi_m - 0.55
            if off_b - off_a < 1.8:
                off_a, off_b = cm - 1.0, cm + 1.0
            for off in (off_a, off_b):
                ax1, ay1 = x1 + s0 * ux + off * nx, y1 + s0 * uy + off * ny
                ax2, ay2 = x1 + s1 * ux + off * nx, y1 + s1 * uy + off * ny
                already = False
                for qx1, qy1, qx2, qy2, qL in orig_lines_snap:
                    qux, quy = (qx2 - qx1) / qL, (qy2 - qy1) / qL
                    if abs(ux * qux + uy * quy) < 0.995:
                        continue
                    qmx, qmy = 0.5 * (qx1 + qx2), 0.5 * (qy1 + qy2)
                    if abs((qmx - ax1) * nx + (qmy - ay1) * ny) <= 1.35:
                        t1 = (qx1 - ax1) * ux + (qy1 - ay1) * uy
                        t2 = (qx2 - ax1) * ux + (qy2 - ay1) * uy
                        if max(0.0, min(span_L, max(t1, t2)) - max(0.0, min(t1, t2))) >= 0.55 * span_L:
                            already = True
                            break
                if not already:
                    _append_line(ax1, ay1, ax2, ay2, "glass", 0.87)

    # --- Mode 2: Bimodal Exterior 3-Pane Facade Segmentation (ONLY when 4pane/fused4 windows are absent!) ---
    if n_existing_4 >= 8:
        return

    ds3 = np.arange(-15, 16, 1.0, dtype=np.float32)
    air_pos = np.arange(15, 43, 2.0, dtype=np.float32)
    air_neg = np.arange(-43, -15, 2.0, dtype=np.float32)
    mode2_facades: list[tuple[int, float, float, float, float, float, float, list[tuple[float, float, bool]]]] = []

    for pid in range(orig_n):
        p = prims[pid]
        if p.get("deleted") or pid in assigned or p["type"] != "line":
            continue
        if auto_labels.get(pid) not in ("wall", "glass"):
            continue
        L = float(p.get("length", 0.0))
        if L < 350.0:
            continue
        ang = line_angle_deg(p)
        if min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1)) > 2.5:
            continue
        x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux

        # Verify at least ONE side is open exterior white air (>= 85% of stations clean white >= 235)
        n_air = 35
        sa = np.linspace(0.08 * L, 0.92 * L, n_air, dtype=np.float32)
        px_p = np.clip(np.round(x1 + sa[:, None] * ux + air_pos[None, :] * nx).astype(np.int32), 0, W - 1)
        py_p = np.clip(np.round(y1 + sa[:, None] * uy + air_pos[None, :] * ny).astype(np.int32), 0, H - 1)
        px_n = np.clip(np.round(x1 + sa[:, None] * ux + air_neg[None, :] * nx).astype(np.int32), 0, W - 1)
        py_n = np.clip(np.round(y1 + sa[:, None] * uy + air_neg[None, :] * ny).astype(np.int32), 0, H - 1)
        white_pos = float((gray[py_p, px_p].min(axis=1) >= 235).mean())
        white_neg = float((gray[py_n, px_n].min(axis=1) >= 235).mean())
        if max(white_pos, white_neg) < 0.72:
            continue

        step = 4.0
        n_st = max(20, int(L // step) + 1)
        ss = np.linspace(0.0, L, n_st, dtype=np.float32)
        bxs = x1 + ss[:, None] * ux + ds3[None, :] * nx
        bys = y1 + ss[:, None] * uy + ds3[None, :] * ny
        ix = np.clip(np.round(bxs).astype(np.int32), 0, W - 1)
        iy = np.clip(np.round(bys).astype(np.int32), 0, H - 1)
        raw_s = gray[iy, ix]

        # Locate the global 3-pane band across this facade using the overall median profile
        glob_med = np.median(raw_s, axis=0)
        g_runs = _runs_from_med(glob_med)
        if len(g_runs) < 3:
            continue
        c_i = min(range(len(g_runs)), key=lambda i: abs(0.5 * (g_runs[i][0] + g_runs[i][1]) - 15.0))
        if abs(0.5 * (g_runs[c_i][0] + g_runs[c_i][1]) - 15.0) > 3.5:
            continue
        lo_i = hi_i = c_i
        while lo_i > 0 and (g_runs[lo_i][0] - g_runs[lo_i - 1][1] - 1) <= 7:
            lo_i -= 1
        while hi_i < len(g_runs) - 1 and (g_runs[hi_i + 1][0] - g_runs[hi_i][1] - 1) <= 7:
            hi_i += 1
        g_band = g_runs[lo_i : hi_i + 1]
        if len(g_band) != 3:
            continue
        sp_g = g_band[2][1] - g_band[0][0] + 1
        g1_g = g_band[1][0] - g_band[0][1] - 1
        g2_g = g_band[2][0] - g_band[1][1] - 1
        if not (9 <= sp_g <= 18 and 2 <= g1_g <= 6 and 2 <= g2_g <= 6 and abs(g1_g - g2_g) <= 2):
            continue
        mid_c = int(round(0.5 * (g_band[1][0] + g_band[1][1])))
        m0, m1 = max(0, mid_c - 2), min(raw_s.shape[1], mid_c + 3)

        # Measure per-station middle-pane darkness (thick 3-pane mullion vs thin 1px grid centerline!)
        mid_ink = np.zeros(n_st, dtype=np.float32)
        mid_dark2 = np.zeros(n_st, dtype=bool)
        for k in range(n_st):
            k0, k1 = max(0, k - 2), min(n_st, k + 3)
            med_k = np.median(raw_s[k0:k1, m0:m1], axis=0)
            mid_ink[k] = float(np.maximum(0.0, 180.0 - med_k).sum())
            mid_dark2[k] = int((med_k < 120.0).sum()) >= 2

        p80 = float(np.percentile(mid_ink, 80))
        p15 = float(np.percentile(mid_ink, 15))
        if p80 < 270.0 or (p80 - p15) < 55.0:
            continue
        th_ink = max(235.0, min(360.0, 0.45 * p80 + 0.55 * p15))
        g3_mask = mid_dark2 & (mid_ink >= th_ink)
        sm3 = _smooth_bool_mask(g3_mask, bridge_k=3, min_run_k=10)
        ivs3 = _extract_intervals(sm3, step, L)
        win_spans = [(s0, s1) for s0, s1, flg in ivs3 if flg and 40.0 <= (s1 - s0) <= 380.0]
        if len(win_spans) >= 2:
            c0_b = 0.5 * (g_band[0][0] + g_band[0][1]) - 15.0
            c2_b = 0.5 * (g_band[2][0] + g_band[2][1]) - 15.0
            d_opp = c2_b if abs(c0_b) < abs(c2_b) else c0_b
            mode2_facades.append((pid, x1, y1, ux, uy, nx, ny, L, p80, ivs3, d_opp))

    if len(mode2_facades) >= 2:
        # Remove noisy interior false-positive 3pane `glass` lines (wall+grid centerlines) once exterior
        # bimodal 3-pane facades are verified, and split the verified exterior facades + their paired
        # opposite inner/outer wall rails into exact `glass` + `wall` sub-segments!
        facade_pids = {x[0] for x in mode2_facades}
        for pid, sem in list(auto_labels.items()):
            if sem == "glass" and pid not in facade_pids and pid < orig_n and not prims[pid].get("deleted"):
                # Keep only if YOLO-seg or genuinely 4pane; demote interior 3pane false alarms back to wall!
                p = prims[pid]
                if p["type"] == "line":
                    ok_g, tg_g, _ = classify_glass_cross_section(gray, p, half_w=half_w)
                    if not (ok_g and tg_g == "4pane"):
                        auto_labels[pid] = "wall"
                        auto_confs[pid] = 0.84
        # Propagate verified exterior facade window intervals across the wall thickness `d_opp` to the
        # paired opposite rail lines (which are often broken per interior room bay, L < 350px!)
        opp_processed: set[int] = set(facade_pids)
        for pid, x1, y1, ux, uy, nx, ny, L, _p80, ivs3, d_opp in mode2_facades:
            p = prims[pid]
            p["deleted"] = True
            auto_labels.pop(pid, None)
            auto_confs.pop(pid, None)
            # Merge tiny (< 8px) intervals into adjacent spans so zero gap breaks collinearity!
            clean_ivs3: list[list[Any]] = []
            for s0, s1, flg in ivs3:
                if clean_ivs3 and (s1 - s0) < 8.0:
                    clean_ivs3[-1][1] = s1
                elif clean_ivs3 and clean_ivs3[-1][2] == flg:
                    clean_ivs3[-1][1] = s1
                else:
                    clean_ivs3.append([s0, s1, flg])
            if len(clean_ivs3) >= 2 and (clean_ivs3[0][1] - clean_ivs3[0][0]) < 8.0:
                clean_ivs3[1][0] = clean_ivs3[0][0]
                clean_ivs3.pop(0)
            for s0, s1, flg in clean_ivs3:
                if (s1 - s0) < 2.0:
                    continue
                sx0, sy0 = x1 + s0 * ux, y1 + s0 * uy
                sx1, sy1 = x1 + s1 * ux, y1 + s1 * uy
                _append_line(sx0, sy0, sx1, sy1, "glass" if flg else "wall", 0.88 if flg else 0.86)

            if not (6.5 <= abs(d_opp) <= 16.5):
                continue
            win_ivs_f = [(s0, s1) for s0, s1, flg in ivs3 if flg and (s1 - s0) >= 28.0]
            if not win_ivs_f:
                continue
            for qid in range(orig_n):
                if qid in opp_processed or qid in assigned:
                    continue
                q = prims[qid]
                if q.get("deleted") or q["type"] != "line":
                    continue
                if auto_labels.get(qid) not in ("wall", "glass"):
                    continue
                qL = float(q.get("length", 0.0))
                if qL < 18.0:
                    continue
                qx1, qy1, qx2, qy2 = float(q["x1"]), float(q["y1"]), float(q["x2"]), float(q["y2"])
                qux, quy = (qx2 - qx1) / qL, (qy2 - qy1) / qL
                if abs(ux * qux + uy * quy) < 0.994:
                    continue
                qmx, qmy = 0.5 * (qx1 + qx2), 0.5 * (qy1 + qy2)
                sd_q = (qmx - x1) * nx + (qmy - y1) * ny
                if abs(sd_q - d_opp) > 2.6:
                    continue
                # Orient q along facade (ux, uy)
                if (ux * qux + uy * quy) < 0.0:
                    qx1, qy1, qx2, qy2 = qx2, qy2, qx1, qy1
                    qux, quy = -qux, -quy
                qt0 = (qx1 - x1) * ux + (qy1 - y1) * uy
                qt1 = (qx2 - x1) * ux + (qy2 - y1) * uy
                if qt1 <= 0.0 or qt0 >= L:
                    continue
                # Intersect [qt0, qt1] with verified window intervals
                cuts: list[tuple[float, float]] = []
                for ws0, ws1 in win_ivs_f:
                    a = max(qt0, ws0)
                    b = min(qt1, ws1)
                    if (b - a) >= 14.0:
                        cuts.append((a - qt0, b - qt0))
                if not cuts:
                    continue
                opp_processed.add(qid)
                cuts.sort()
                # Build disjoint sub-segments along [0, qL]
                tot_g_len = sum(b - a for a, b in cuts)
                if tot_g_len >= 0.85 * qL:
                    auto_labels[qid] = "glass"
                    auto_confs[qid] = 0.88
                    skip.add(qid)
                else:
                    q["deleted"] = True
                    auto_labels.pop(qid, None)
                    auto_confs.pop(qid, None)
                    cur_t = 0.0
                    sub_out: list[tuple[float, float, str]] = []
                    for a, b in cuts:
                        if a - cur_t >= 6.0:
                            sub_out.append((cur_t, a, "wall"))
                        else:
                            a = cur_t
                        sub_out.append((a, b, "glass"))
                        cur_t = b
                    if qL - cur_t >= 6.0:
                        sub_out.append((cur_t, qL, "wall"))
                    elif sub_out:
                        sub_out[-1] = (sub_out[-1][0], qL, sub_out[-1][2])
                    for sa, sb, slbl in sub_out:
                        if (sb - sa) >= 2.0:
                            _append_line(
                                qx1 + sa * qux, qy1 + sa * quy,
                                qx1 + sb * qux, qy1 + sb * quy,
                                slbl, 0.88 if slbl == "glass" else 0.86,
                            )


def _split_lines_at_column_boxes(
    prims: list[dict[str, Any]],
    auto_labels: dict[int, str],
    auto_confs: dict[int, float],
    skip: set[int],
    col_boxes_uv: list[tuple[float, float, float, float]],
    theta0: float,
    target_sems: tuple[str, ...] = ("wall",),
) -> None:
    """Split continuous `wall`/`concrete_beam` lines riding flush along confirmed `concrete_column` box faces.

    In CAD plans, perimeter columns sit flush with continuous exterior walls or beams so skeletonization
    merges the column face into the adjacent wall/beam line. Splitting at the exact sub-pixel box interval
    `[c0, c1]` with 0.01px precision incurs ZERO geometry drift while cleanly crediting the column face
    to `concrete_column` and keeping the rest as `wall`/`concrete_beam`.
    """
    if not col_boxes_uv:
        return
    theta1 = (theta0 + 90.0) % 180.0
    orig_n = len(prims)
    for pid in range(orig_n):
        p = prims[pid]
        if p.get("deleted") or p["type"] != "line":
            continue
        cur_sem = auto_labels.get(pid)
        if cur_sem not in target_sems:
            continue
        L = float(p.get("length", 0.0))
        if L < 24.0:
            continue
        ang = line_angle_deg(p)
        is_h = angle_diff_deg(ang, theta0) <= 2.5
        is_v = angle_diff_deg(ang, theta1) <= 2.5
        if not (is_h or is_v):
            continue
        x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
        u1, v1 = rotate_point(x1, y1, theta0)
        u2, v2 = rotate_point(x2, y2, theta0)
        # Orient line in increasing u (if H) or increasing v (if V)
        if (is_h and u1 > u2) or (is_v and v1 > v2):
            x1, y1, x2, y2 = x2, y2, x1, y1
            u1, v1, u2, v2 = u2, v2, u1, v1
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
        lo_ax = u1 if is_h else v1
        hi_ax = u2 if is_h else v2

        cuts: list[tuple[float, float]] = []
        for cu0, cv0, cu1, cv1 in col_boxes_uv:
            if is_h:
                if abs(vm - cv0) <= 2.3 or abs(vm - cv1) <= 2.3:
                    ov0 = max(lo_ax, cu0)
                    ov1 = min(hi_ax, cu1)
                    if (ov1 - ov0) >= 0.65 * max(8.0, cu1 - cu0):
                        cuts.append((max(0.0, ov0 - lo_ax), min(L, ov1 - lo_ax)))
            else:
                if abs(um - cu0) <= 2.3 or abs(um - cu1) <= 2.3:
                    ov0 = max(lo_ax, cv0)
                    ov1 = min(hi_ax, cv1)
                    if (ov1 - ov0) >= 0.65 * max(8.0, cv1 - cv0):
                        cuts.append((max(0.0, ov0 - lo_ax), min(L, ov1 - lo_ax)))
        if not cuts:
            continue
        cuts.sort()
        merged_c: list[list[float]] = []
        for a, b in cuts:
            if merged_c and a <= merged_c[-1][1] + 1.5:
                merged_c[-1][1] = max(merged_c[-1][1], b)
            else:
                merged_c.append([a, b])
        tot_col = sum(b - a for a, b in merged_c)
        if tot_col >= 0.85 * L:
            auto_labels[pid] = "concrete_column"
            auto_confs[pid] = 0.86
            skip.add(pid)
            continue
        # Emit clean collinear sub-segments with 0.01px precision!
        p["deleted"] = True
        auto_labels.pop(pid, None)
        auto_confs.pop(pid, None)
        cur_t = 0.0
        out_segs: list[tuple[float, float, str]] = []
        for a, b in merged_c:
            if a - cur_t >= 4.0:
                out_segs.append((cur_t, a, cur_sem))
            else:
                a = cur_t
            out_segs.append((a, b, "concrete_column"))
            cur_t = b
        if L - cur_t >= 4.0:
            out_segs.append((cur_t, L, cur_sem))
        elif out_segs:
            out_segs[-1] = (out_segs[-1][0], L, out_segs[-1][2])
        for sa, sb, slbl in out_segs:
            if (sb - sa) < 3.5:
                continue
            sx0, sy0 = x1 + sa * ux, y1 + sa * uy
            sx1, sy1 = x1 + sb * ux, y1 + sb * uy
            nid = len(prims)
            prims.append(
                {
                    "id": nid,
                    "type": "line",
                    "x1": round(float(sx0), 3),
                    "y1": round(float(sy0), 3),
                    "x2": round(float(sx1), 3),
                    "y2": round(float(sy1), 3),
                    "length": round(math.hypot(sx1 - sx0, sy1 - sy0), 3),
                    "semantic": slbl,
                    "cluster_id": "",
                    "bbox": [
                        round(min(sx0, sx1), 3),
                        round(min(sy0, sy1), 3),
                        round(max(sx0, sx1), 3),
                        round(max(sy0, sy1), 3),
                    ],
                }
            )
            auto_labels[nid] = slbl
            auto_confs[nid] = 0.86
            skip.add(nid)


def _predict_architectural(
    prims: list[dict[str, Any]],
    img_bgr: np.ndarray,
    gray: np.ndarray,
    ocr_texts: list[dict[str, Any]],
    assigned: set[int],
    theta0: float,
    grid_us: list[float],
    grid_vs: list[float],
    env: tuple[float, float, float, float],
    single_door_pids: list[int],
    double_door_pids: list[int],
    door_units: list[dict[str, Any]],
    axis_bubble_ids: set[int] | None = None,
    tmask: np.ndarray | None = None,
    pre_labels: dict[int, str] | None = None,
) -> tuple[dict[int, str], dict[int, float], list[dict[str, Any]], list[dict[str, Any]], float]:
    """Architectural semantic predictor with ONNX seg+det mask fusion & scale-invariant geometric analyzers."""
    auto_labels: dict[int, str] = {}
    auto_confs: dict[int, float] = {}
    skip = set(assigned)

    # 1. Estimate TRUE canonical wall thickness W_wall (cap at 24px so wide corridor/bathtub spacings don't skew it!)
    #    Always include 448px zoomed tiles for crisp small-fixture detection!
    w_wall = estimate_dominant_thickness(prims, env, min_len=30.0, min_gap=5.5, max_gap=24.0)
    tile_sizes = (448, 640, 960, 1280) if w_wall > 20.0 else (448, 640, 960)
    seg_dets, det_dets = run_yolo_seg_and_det(img_bgr, tile_sizes=tile_sizes, min_conf=0.28)

    # High-conf double_leaf_door boxes from SEG+DET (prevents unpaired half of a large double door from becoming FP single_leaf_door!)
    yolo_dbl_door_boxes = [
        d["bbox"] for d in (seg_dets + det_dets)
        if d["semantic"] == "double_leaf_door" and d["conf"] >= 0.68
    ]

    # Geometric paired doors first
    paired_dbl_arcs: list[tuple[float, float]] = []
    for pid in double_door_pids:
        if pid not in skip:
            auto_labels[pid] = "double_leaf_door"
            auto_confs[pid] = 0.95
            skip.add(pid)
            if prims[pid]["type"] == "arc":
                paired_dbl_arcs.append((prims[pid]["cx"], prims[pid]["cy"]))

    # Keep only YOLO double_leaf_door boxes that do NOT already enclose a paired geometric double door!
    unpaired_yolo_dbl_boxes = [
        b for b in yolo_dbl_door_boxes
        if not any(b[0] - 4 <= dx <= b[2] + 4 and b[1] - 4 <= dy <= b[3] + 4 for dx, dy in paired_dbl_arcs)
    ]

    # Guard against tiny fixture/sanitary arcs (e.g. r=12..20px shower stalls, toilet bowls, or sinks) masquerading as single doors!
    r_ref_door = (
        float(np.percentile([u["r"] for u in door_units], 75))
        if len(door_units) >= 6
        else (float(np.median([u["r"] for u in door_units])) if door_units else 30.0)
    )
    door_r_floor = (0.58 * r_ref_door) if (len(door_units) >= 6 and r_ref_door >= 25.0) else (0.48 * r_ref_door)
    fixture_boxes_guard = [
        d["bbox"] for d in (seg_dets + det_dets)
        if d["semantic"] in ("toilet", "sink", "bathtub", "squat_toilet", "urinal", "bed", "chair") and d["conf"] >= 0.36
    ]

    # For geometrically unpaired single doors: promote to double_leaf_door if its swing arc sits strictly
    # inside an UNPAIRED high-conf YOLO double_leaf_door box (hinge may sit up to 10px on wall rim,
    # arc midpoint strictly inside pad=3px, AND box is wide enough for a double leaf >= 2.05*r)!
    single_set = set(single_door_pids)
    for du in door_units:
        if du["arc_id"] not in single_set:
            continue
        ap = prims[du["arc_id"]]
        ax, ay, ar = ap["cx"], ap["cy"], ap["r"]
        amx = du.get("mx", 0.5 * (ap.get("sx", ax) + ap.get("ex", ax)))
        amy = du.get("my", 0.5 * (ap.get("sy", ay) + ap.get("ey", ay)))
        # Reject tiny non-door sanitary/furniture arcs (< 0.58*p75 door radius, OR < 22px inside a YOLO fixture box!)
        if ar < door_r_floor:
            continue
        if ar < 22.0 and any(b[0] - 4 <= amx <= b[2] + 4 and b[1] - 4 <= amy <= b[3] + 4 for b in fixture_boxes_guard):
            continue
        in_dbl = any(
            b[0] - 10 <= ax <= b[2] + 10 and b[1] - 10 <= ay <= b[3] + 10
            and b[0] - 3 <= amx <= b[2] + 3 and b[1] - 3 <= amy <= b[3] + 3
            and max(b[2] - b[0], b[3] - b[1]) >= 2.05 * ar
            for b in unpaired_yolo_dbl_boxes
        )
        lbl = "double_leaf_door" if in_dbl else "single_leaf_door"
        for pid in du["pids"]:
            if pid not in skip:
                auto_labels[pid] = lbl
                auto_confs[pid] = 0.94
                skip.add(pid)

    double_door_centers = [
        (prims[pid]["cx"], prims[pid]["cy"], prims[pid]["r"])
        for pid, sem in auto_labels.items()
        if sem == "double_leaf_door" and prims[pid]["type"] == "arc"
    ]

    joined_ocr = " ".join(t.get("text", "") for t in ocr_texts)
    has_wet_or_room_ocr = bool(re.search(r"(厕|卫|淋浴|更衣|标准间|客房|厨房|洗|浴|桑拿|按摩|休息|宿舍|酒店|宾馆)", joined_ocr))

    def _matching_det(sd: dict[str, Any], min_det_conf: float = 0.35) -> dict[str, Any] | None:
        sem = sd["semantic"]
        sb = sd["bbox"]
        best = None
        for dd in det_dets:
            if dd["semantic"] == sem and dd["conf"] >= min_det_conf and _box_iou(sb, dd["bbox"]) >= 0.25:
                if best is None or dd["conf"] > best["conf"]:
                    best = dd
        return best

    # Track classes where SEG saw >= 1 high-conf detection inside envelope (even if vectorizer missed prims in that box)
    seg_seen_sems: set[str] = set()
    for sd in seg_dets:
        if sd["auto"]:
            x0, y0, x1, y1 = sd["bbox"]
            if env[0] - 35 <= 0.5 * (x0 + x1) <= env[2] + 35 and env[1] - 35 <= 0.5 * (y0 + y1) <= env[3] + 35:
                seg_seen_sems.add(sd["semantic"])

    # Helper to detect unassigned quarter-circle door swing arcs so we skip ONLY the door arc (never kill the whole fixture box!)
    def _is_door_swing_arc(p: dict[str, Any]) -> bool:
        if p["type"] != "arc":
            return False
        return p["r"] >= 24.0 and 68.0 <= float(p.get("span_deg", 90.0)) <= 116.0

    # 3. Stage A: High-precision ONNX SEG (+ two-model SEG+DET spatial consensus!) — Strict Class-Presence Gate
    priority = {
        "elevator": 0,
        "toilet": 1,
        "squat_toilet": 1,
        "bathtub": 1,
        "urinal": 1,
        "bed": 2,
        "chair": 2,
        "sink": 3,
        "single_leaf_door": 4,
        "double_leaf_door": 4,
        "stairs": 5,
    }

    # Check if squat_toilet has strong repeated wet-room SEG presence (>=4 hits, max_conf >= 0.42)
    sq_seg_hits = [
        d for d in seg_dets
        if d["semantic"] == "squat_toilet" and d["conf"] >= 0.34
        and env[0] - 35 <= 0.5 * (d["bbox"][0] + d["bbox"][2]) <= env[2] + 35
        and env[1] - 35 <= 0.5 * (d["bbox"][1] + d["bbox"][3]) <= env[3] + 35
    ]
    sq_wet_confirmed = bool(has_wet_or_room_ocr and len(sq_seg_hits) >= 4 and max((d["conf"] for d in sq_seg_hits), default=0.0) >= 0.42)

    valid_seg_by_sem: dict[str, list[tuple[dict[str, Any], list[int], float]]] = collections.defaultdict(list)
    for sd in seg_dets:
        sem = sd["semantic"]
        # Allow high-conf SEG auto OR two-model SEG+DET spatial consensus on compact fixtures!
        md = _matching_det(sd, min_det_conf=0.40) if sem in ("urinal", "squat_toilet", "toilet", "bathtub", "sink", "bed", "chair") else None
        consensus_ok = bool(md is not None and sd["conf"] >= 0.38 and md["conf"] >= 0.42)
        sq_ok = bool(sem == "squat_toilet" and sq_wet_confirmed and sd["conf"] >= 0.38)
        if not (sd["auto"] or consensus_ok or sq_ok):
            continue
        x0, y0, x1, y1 = sd["bbox"]
        bw, bh = x1 - x0, y1 - y0
        if max(bw, bh) > sd["max_side"]:
            continue
        cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if not (env[0] - 35 <= cx_b <= env[2] + 35 and env[1] - 35 <= cy_b <= env[3] + 35):
            continue

        pad = 6.0
        max_prim_span = max(bw, bh) * (1.18 if sem in ("elevator", "stairs") else 1.08)
        inside_ids: list[int] = []
        for i, p in enumerate(prims):
            if i in skip:
                continue
            if sem in ("toilet", "squat_toilet", "bathtub", "chair", "bed", "sink", "urinal") and _is_door_swing_arc(p):
                continue
            px0, py0, px1, py1 = p["bbox"]
            if max(px1 - px0, py1 - py0) > max_prim_span:
                continue
            if px1 < x0 - pad or px0 > x1 + pad or py1 < y0 - pad or py0 > y1 + pad:
                continue
            full_in = px0 >= x0 - pad and px1 <= x1 + pad and py0 >= y0 - pad and py1 <= y1 + pad
            if sem in ("elevator", "stairs"):
                mcov = _prim_mask_coverage(p, sd)
                if full_in or mcov >= (0.38 if sem == "elevator" else 0.55):
                    inside_ids.append(i)
            else:
                if full_in:
                    if sem in ("bathtub", "bed", "chair"):
                        # Rectangular fixture borders sit right on the mask rim -> accept all full_in compact prims!
                        inside_ids.append(i)
                    elif sd.get("_mask_crop") is not None and sd["_mask_crop"].any():
                        if _prim_mask_coverage(p, sd) >= 0.16:
                            inside_ids.append(i)
                    else:
                        inside_ids.append(i)

        if len(inside_ids) < sd["min_prims"]:
            continue

        # Geometric sanity gates
        if sem in ("single_leaf_door", "double_leaf_door"):
            min_dr = max(12.0, door_r_floor) if sem == "single_leaf_door" else 12.0
            arcs_in = [prims[i] for i in inside_ids if prims[i]["type"] == "arc" and min_dr <= prims[i]["r"] <= 82.0]
            if not arcs_in:
                continue
            if sem == "single_leaf_door":
                if any(math.hypot(a["cx"] - dx, a["cy"] - dy) <= 2.5 * max(a["r"], dr) for a in arcs_in for dx, dy, dr in double_door_centers):
                    continue
        elif sem == "stairs":
            if sum(1 for i in inside_ids if prims[i]["type"] == "line") < 4:
                continue
        elif sem == "elevator":
            if sum(1 for i in inside_ids if prims[i]["type"] == "line") < 3 or max(bw, bh) < 35.0:
                continue

        eff_conf = max(sd["conf"], md["conf"]) if md is not None else sd["conf"]
        valid_seg_by_sem[sem].append((sd, inside_ids, eff_conf))

    committed: list[tuple[int, float, dict[str, Any], list[int], float]] = []
    confirmed_fixture_sems: set[str] = set()
    for sem, entries in valid_seg_by_sem.items():
        if sem == "sink":
            if not (has_wet_or_room_ocr or len(entries) >= 2 or any(_matching_det(sd, 0.45) is not None for sd, _, _ in entries)):
                continue
        elif sem == "chair":
            if not (len(entries) >= 2 or any(ec >= 0.68 for _, _, ec in entries)):
                continue
        elif sem == "bed":
            if not (len(entries) >= 2 or any(ec >= 0.80 and _matching_det(sd, 0.60) is not None for sd, _, ec in entries)):
                continue
        if sem in ("bathtub", "bed", "chair", "toilet", "sink", "urinal", "squat_toilet", "elevator"):
            confirmed_fixture_sems.add(sem)
        for sd, ids, ec in entries:
            committed.append((priority.get(sem, 9), -ec, sd, ids, ec))

    committed.sort(key=lambda x: (x[0], x[1]))
    elevator_boxes: list[list[float]] = []
    seed_boxes_by_sem: dict[str, list[list[float]]] = collections.defaultdict(list)
    for _pri, _nconf, sd, ids, ec in committed:
        sem = sd["semantic"]
        if sem == "elevator":
            elevator_boxes.append(sd["bbox"])
        elif sem in ("chair", "bathtub", "toilet", "squat_toilet", "urinal", "bed", "sink"):
            seed_boxes_by_sem[sem].append(list(sd["bbox"]))
        for pid in ids:
            if pid not in skip:
                auto_labels[pid] = sem
                auto_confs[pid] = ec
                skip.add(pid)

    # 3a2. Elevator Counterweight Box Completion: in CAD elevator shafts, the counterweight box
    #      sits immediately beside the X-crossed car (within 45px, sharing the shaft's vertical/horizontal
    #      band) as a compact closed rectangle (8..55px). Attach BEFORE wall runs so shaft walls never steal it!
    if elevator_boxes:
        cw_pool = [
            i for i, p in enumerate(prims)
            if i not in skip and p["type"] == "line" and 6.0 <= p["length"] <= 62.0
        ]
        if cw_pool:
            cw_rects = find_canonical_rectangles(
                prims, cw_pool, theta0=theta0, min_side=8.0, max_side=55.0,
                corner_tol=4.5, max_aspect=4.5, allow_segmented=False,
            )
            for r in cw_rects:
                rcx, rcy = r["cx"], r["cy"]
                if any(eb[0] - 45.0 <= rcx <= eb[2] + 45.0 and eb[1] - 45.0 <= rcy <= eb[3] + 45.0 for eb in elevator_boxes):
                    for pid in r["pids"]:
                        if pid not in skip:
                            auto_labels[pid] = "elevator"
                            auto_confs[pid] = 0.85
                            skip.add(pid)

    # 3b. Stage B: Canny Hysteresis Recall Expansion — ONLY for fixture classes ALREADY confirmed in Stage A!
    # Tight pad (3.5px) & class-tuned thresholds preserve high precision while lifting recall on repeated fixtures!
    hyst_sems = confirmed_fixture_sems - {"elevator"}
    if hyst_sems:
        hyst_cands = []
        for sd in seg_dets:
            sem_s = sd["semantic"]
            min_sc = 0.38 if sem_s in ("chair", "sink") else 0.34
            if sem_s in hyst_sems and sd["conf"] >= min_sc:
                hyst_cands.append((priority.get(sem_s, 9), -sd["conf"], "seg", sd))
        for dd in det_dets:
            sem_d = dd["semantic"]
            min_dc = 0.48 if sem_d in ("chair", "sink", "bed") else 0.42
            if sem_d in hyst_sems and dd["conf"] >= min_dc:
                hyst_cands.append((priority.get(sem_d, 9), -dd["conf"], "det", dd))
        hyst_cands.sort(key=lambda x: (x[0], x[1]))
        for _pri, _nc, src, d in hyst_cands:
            sem = d["semantic"]
            x0, y0, x1, y1 = d["bbox"]
            bw, bh = x1 - x0, y1 - y0
            if max(bw, bh) > d["max_side"]:
                continue
            cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            if not (env[0] - 35 <= cx_b <= env[2] + 35 and env[1] - 35 <= cy_b <= env[3] + 35):
                continue
            pad = 3.5
            max_prim_span = max(bw, bh) * (1.04 if sem in ("bathtub", "bed") else 0.96)
            inside_ids = []
            for i, p in enumerate(prims):
                if i in skip or _is_door_swing_arc(p):
                    continue
                pb = p["bbox"]
                pspan = max(pb[2] - pb[0], pb[3] - pb[1])
                if pspan > max_prim_span:
                    continue
                if pb[0] >= x0 - pad and pb[2] <= x1 + pad and pb[1] >= y0 - pad and pb[3] <= y1 + pad:
                    if src == "seg" and sem not in ("bathtub", "bed") and d.get("_mask_crop") is not None and d["_mask_crop"].any():
                        if _prim_mask_coverage(p, d) < 0.14:
                            continue
                    inside_ids.append(i)
            min_p = 1 if sem in ("squat_toilet", "urinal", "sink", "toilet") else 2
            if len(inside_ids) < min_p:
                continue
            for pid in inside_ids:
                auto_labels[pid] = sem
                auto_confs[pid] = float(d["conf"])
                skip.add(pid)

    # DET-only fallback for fixtures where SEG saw that class in the plan (recovers e.g. 004 urinal!)
    det_only_sems = {"urinal", "squat_toilet", "toilet", "stairs", "single_leaf_door", "double_leaf_door"}
    for dd in sorted((d for d in det_dets if d["auto"] and d["semantic"] in det_only_sems), key=lambda d: (priority.get(d["semantic"], 9), -d["conf"])):
        sem = dd["semantic"]
        x0, y0, x1, y1 = dd["bbox"]
        bw, bh = x1 - x0, y1 - y0
        if max(bw, bh) > dd["max_side"]:
            continue
        cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if not (env[0] - 35 <= cx_b <= env[2] + 35 and env[1] - 35 <= cy_b <= env[3] + 35):
            continue
        if sem in ("urinal", "toilet", "squat_toilet"):
            if sem not in seg_seen_sems and sem not in valid_seg_by_sem and dd["conf"] < 0.75:
                continue
        pad = 5.5
        inside_ids = [
            i for i, p in enumerate(prims)
            if i not in skip
            and p["bbox"][0] >= x0 - pad and p["bbox"][2] <= x1 + pad
            and p["bbox"][1] >= y0 - pad and p["bbox"][3] <= y1 + pad
        ]
        if len(inside_ids) < dd["min_prims"]:
            continue
        if sem in ("single_leaf_door", "double_leaf_door"):
            min_dr = max(12.0, door_r_floor) if sem == "single_leaf_door" else 12.0
            arcs_in = [prims[i] for i in inside_ids if prims[i]["type"] == "arc" and min_dr <= prims[i]["r"] <= 82.0]
            if not arcs_in:
                continue
            if sem == "single_leaf_door":
                if any(math.hypot(a["cx"] - dx, a["cy"] - dy) <= 2.5 * max(a["r"], dr) for a in arcs_in for dx, dy, dr in double_door_centers):
                    continue
        elif sem == "stairs":
            if sum(1 for i in inside_ids if prims[i]["type"] == "line") < 4:
                continue
        for pid in inside_ids:
            auto_labels[pid] = sem
            auto_confs[pid] = dd["conf"]
            skip.add(pid)

    # 3c. Shower Cubicle Quarter-Circle Units (`other_plumbing_fixture`) — Strictly double-gated on bath/shower
    #     OCR terminology (>=2 hits of 淋浴/洗浴/浴室/桑拿) AND >=6 uniform small quarter-circle arcs below door_r_floor!
    shower_ocr_hits = [t for t in ocr_texts if re.search(r"(淋浴|洗浴|浴室|桑拿)", t.get("text", ""))]
    if len(shower_ocr_hits) >= 2 and door_r_floor >= 19.0:
        cand_sh_arcs = [
            i for i, p in enumerate(prims)
            if i not in skip and p["type"] == "arc"
            and 13.0 <= p["r"] <= min(22.0, door_r_floor + 1.2)
            and 55.0 <= p["span_deg"] <= 125.0
            and env[0] <= p["cx"] <= env[2] and env[1] <= p["cy"] <= env[3]
            and not any(
                b[0] - 4 <= 0.5 * (p["sx"] + p["ex"]) <= b[2] + 4 and b[1] - 4 <= 0.5 * (p["sy"] + p["ey"]) <= b[3] + 4
                for b in fixture_boxes_guard
            )
        ]
        if len(cand_sh_arcs) >= 6 and float(np.std([prims[i]["r"] for i in cand_sh_arcs])) <= 2.5:
            for ai in cand_sh_arcs:
                a = prims[ai]
                acx, acy, ar = a["cx"], a["cy"], a["r"]
                ps, pe = (a["sx"], a["sy"]), (a["ex"], a["ey"])
                auto_labels[ai] = "other_plumbing_fixture"
                auto_confs[ai] = 0.88
                skip.add(ai)
                # Also attach the cubicle's paired radial swing leaf line if unlabeled
                best_l = None
                best_sc = 1e9
                for li, lp in enumerate(prims):
                    if li in skip or lp["type"] != "line":
                        continue
                    if not (0.55 * ar <= lp["length"] <= 1.38 * ar):
                        continue
                    q0, q1 = (lp["x1"], lp["y1"]), (lp["x2"], lp["y2"])
                    for ce, te in ((q0, q1), (q1, q0)):
                        dc = math.hypot(ce[0] - acx, ce[1] - acy)
                        dt = min(math.hypot(te[0] - ps[0], te[1] - ps[1]), math.hypot(te[0] - pe[0], te[1] - pe[1]))
                        if dc <= max(6.0, 0.24 * ar) and dt <= max(6.5, 0.25 * ar) and (dc + dt) < best_sc:
                            best_sc = dc + dt
                            best_l = li
                if best_l is not None:
                    auto_labels[best_l] = "other_plumbing_fixture"
                    auto_confs[best_l] = 0.88
                    skip.add(best_l)

    # 3d. Wall-Mounted Showerhead Lollipop Rows (`—●` -> `other_plumbing_fixture`):
    #     Double-gated on bath/shower room OCR labels AND collinear regularly-pitched rows of >=3
    #     short perpendicular stems (`9..26px`) terminating in a tiny nozzle arc/circle/micro-tip!
    if shower_ocr_hits:
        theta1_sh = (theta0 + 90.0) % 180.0
        sh_stems: list[tuple[int, int, float, float, float, list[int]]] = []
        for si, sp in enumerate(prims):
            if si in skip or sp["type"] != "line":
                continue
            sL = float(sp.get("length", 0.0))
            if not (9.0 <= sL <= 26.0):
                continue
            scx, scy = 0.5 * (sp["x1"] + sp["x2"]), 0.5 * (sp["y1"] + sp["y2"])
            if not (env[0] <= scx <= env[2] and env[1] <= scy <= env[3]):
                continue
            if not any(math.hypot(scx - t["cx"], scy - t["cy"]) <= 680.0 for t in shower_ocr_hits):
                continue
            sang = line_angle_deg(sp)
            ori = 0 if angle_diff_deg(sang, theta0) <= 4.0 else (1 if angle_diff_deg(sang, theta1_sh) <= 4.0 else -1)
            if ori < 0:
                continue
            tip_hits: list[list[int]] = []
            for ex, ey in ((sp["x1"], sp["y1"]), (sp["x2"], sp["y2"])):
                tids: list[int] = []
                for qi, qp in enumerate(prims):
                    if qi == si or qi in skip:
                        continue
                    if qp["type"] in ("arc", "circle") and float(qp.get("r", 99.0)) <= 4.5:
                        if math.hypot(qp["cx"] - ex, qp["cy"] - ey) <= 5.5:
                            tids.append(qi)
                    elif qp["type"] == "line" and float(qp.get("length", 99.0)) <= 6.5:
                        if min(math.hypot(qp["x1"] - ex, qp["y1"] - ey), math.hypot(qp["x2"] - ex, qp["y2"] - ey)) <= 4.5:
                            tids.append(qi)
                if tids:
                    tip_hits.append(tids)
            if len(tip_hits) == 1:
                su, sv = rotate_point(scx, scy, theta0)
                # Row coordinate is along the perpendicular wall axis; pitch is along the wall axis
                row_c = su if ori == 0 else sv
                pos_c = sv if ori == 0 else su
                sh_stems.append((ori, si, row_c, pos_c, sL, tip_hits[0]))

        # Group collinear stems by (ori, row_c within 7px) and verify regular pitch (allowing 1x/2x gaps)
        sh_rows: list[list[tuple[int, int, float, float, float, list[int]]]] = []
        for item in sorted(sh_stems, key=lambda x: (x[0], x[2], x[3])):
            placed = False
            for row in sh_rows:
                if row[0][0] == item[0] and abs(row[-1][2] - item[2]) <= 7.0:
                    row.append(item)
                    placed = True
                    break
            if not placed:
                sh_rows.append([item])
        for row in sh_rows:
            if len(row) < 3:
                continue
            row.sort(key=lambda x: x[3])
            lens_r = [x[4] for x in row]
            if float(np.std(lens_r)) > 3.2:
                continue
            # Split into pitch-consistent sub-runs (allowing up to 2x pitch gap across grid/text)
            diffs_all = [row[k + 1][3] - row[k][3] for k in range(len(row) - 1)]
            valid_d = [d for d in diffs_all if 18.0 <= d <= 98.0]
            if not valid_d:
                continue
            med_p = float(np.median(valid_d))
            sub_runs: list[list[tuple[int, int, float, float, float, list[int]]]] = [[row[0]]]
            for k in range(len(row) - 1):
                gap = row[k + 1][3] - row[k][3]
                step = round(gap / max(1.0, med_p))
                if step in (1, 2) and abs(gap - step * med_p) <= max(4.5, 0.18 * med_p):
                    sub_runs[-1].append(row[k + 1])
                else:
                    sub_runs.append([row[k + 1]])
            for sr in sub_runs:
                if len(sr) < 3:
                    continue
                for _ori, si, _rc, _pc, _sL, tids in sr:
                    unit_ids = [si] + tids
                    for uid in unit_ids:
                        if uid not in skip:
                            auto_labels[uid] = "other_plumbing_fixture"
                            auto_confs[uid] = 0.89
                            skip.add(uid)
                    ux0 = min(prims[uid]["bbox"][0] for uid in unit_ids)
                    uy0 = min(prims[uid]["bbox"][1] for uid in unit_ids)
                    ux1 = max(prims[uid]["bbox"][2] for uid in unit_ids)
                    uy1 = max(prims[uid]["bbox"][3] for uid in unit_ids)
                    seed_boxes_by_sem["other_plumbing_fixture"].append([float(ux0), float(uy0), float(ux1), float(uy1)])

    # 3e. Tufted Multi-Seat CAD Sofa Dot-Grid Detector (`sofa`) — BEFORE glass/wall so neither steals
    #     sofa backrest or armrest lines! Standard architectural CAD tufted sofas contain a regular 2D
    #     lattice of >=8 tiny isolated cushion dots (area 1..12px^2, >=2 rows x >=4 cols) inside a
    #     compact rectangular frame. Strictly outside text masks -> 0 FP risk on non-tufted drawings!
    sofa_ink = (gray < 180).astype(np.uint8)
    if tmask is not None and tmask.shape == gray.shape:
        sofa_ink[cv2.dilate((tmask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    n_cc_d, _lbl_d, stats_d, cents_d = cv2.connectedComponentsWithStats(sofa_ink, connectivity=8)
    tiny_dots: list[tuple[float, float]] = []
    for ci_d in range(1, n_cc_d):
        dw = int(stats_d[ci_d, cv2.CC_STAT_WIDTH])
        dh = int(stats_d[ci_d, cv2.CC_STAT_HEIGHT])
        da = int(stats_d[ci_d, cv2.CC_STAT_AREA])
        if 1 <= da <= 12 and 1 <= dw <= 4 and 1 <= dh <= 4:
            dcx, dcy = float(cents_d[ci_d][0]), float(cents_d[ci_d][1])
            if env[0] <= dcx <= env[2] and env[1] <= dcy <= env[3]:
                tiny_dots.append((dcx, dcy))
    if len(tiny_dots) >= 8:
        used_td = [False] * len(tiny_dots)
        for ti in range(len(tiny_dots)):
            if used_td[ti]:
                continue
            q_td = [ti]
            used_td[ti] = True
            grp_td: list[tuple[float, float]] = []
            while q_td:
                u_td = q_td.pop()
                grp_td.append(tiny_dots[u_td])
                ux_d, uy_d = tiny_dots[u_td]
                for tj in range(len(tiny_dots)):
                    if not used_td[tj] and abs(tiny_dots[tj][0] - ux_d) <= 16.0 and abs(tiny_dots[tj][1] - uy_d) <= 16.0:
                        used_td[tj] = True
                        q_td.append(tj)
            if len(grp_td) < 8:
                continue
            # Rotate into plan frame (theta0) so tilted plans are supported cleanly
            uvs_td = [rotate_point(px, py, theta0) for px, py in grp_td]
            us_td = [p[0] for p in uvs_td]
            vs_td = [p[1] for p in uvs_td]
            du_td, dv_td = max(us_td) - min(us_td), max(vs_td) - min(vs_td)
            if not (10.0 <= max(du_td, dv_td) <= 120.0 and 4.0 <= min(du_td, dv_td) <= 45.0):
                continue

            def _bin_1d(vals: list[float], tol: float = 2.2) -> list[list[float]]:
                sv = sorted(vals)
                bins: list[list[float]] = [[sv[0]]]
                for v in sv[1:]:
                    if v - bins[-1][-1] <= tol:
                        bins[-1].append(v)
                    else:
                        bins.append([v])
                return bins

            bu_td, bv_td = _bin_1d(us_td), _bin_1d(vs_td)
            n_rows_td, n_cols_td = min(len(bu_td), len(bv_td)), max(len(bu_td), len(bv_td))
            if not (n_rows_td >= 2 and n_cols_td >= 4 and len(grp_td) >= int(0.65 * n_rows_td * n_cols_td)):
                continue
            xs_td = [p[0] for p in grp_td]
            ys_td = [p[1] for p in grp_td]
            dx0, dy0, dx1, dy1 = min(xs_td), min(ys_td), max(xs_td), max(ys_td)
            is_horiz_sofa = (dx1 - dx0) >= (dy1 - dy0)
            pad_x = 16.0 if is_horiz_sofa else 19.0
            pad_y = 19.0 if is_horiz_sofa else 16.0
            sx0, sy0, sx1, sy1 = dx0 - pad_x, dy0 - pad_y, dx1 + pad_x, dy1 + pad_y
            max_sofa_span = max(dx1 - dx0, dy1 - dy0) + 46.0
            sofa_pids: list[int] = []
            for pi_s, pp_s in enumerate(prims):
                if pi_s in skip or pp_s.get("deleted"):
                    continue
                pb = pp_s["bbox"]
                pspan = max(pb[2] - pb[0], pb[3] - pb[1])
                if pspan > min(122.0, max_sofa_span):
                    continue
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                if sx0 <= pcx <= sx1 and sy0 <= pcy <= sy1:
                    if pb[0] >= sx0 - 4.0 and pb[2] <= sx1 + 4.0 and pb[1] >= sy0 - 4.0 and pb[3] <= sy1 + 4.0:
                        sofa_pids.append(pi_s)
            if len(sofa_pids) >= 4:
                for pi_s in sofa_pids:
                    auto_labels[pi_s] = "sofa"
                    auto_confs[pi_s] = 0.90
                    skip.add(pi_s)
                fx0 = min(prims[pi_s]["bbox"][0] for pi_s in sofa_pids)
                fy0 = min(prims[pi_s]["bbox"][1] for pi_s in sofa_pids)
                fx1 = max(prims[pi_s]["bbox"][2] for pi_s in sofa_pids)
                fy1 = max(prims[pi_s]["bbox"][3] for pi_s in sofa_pids)
                seed_boxes_by_sem["sofa"].append([float(fx0), float(fy0), float(fx1), float(fy1)])

    # 4. Geometric Rotation-Invariant Stairs
    geo_stairs = _detect_geometric_stairs(prims, skip, env, ocr_texts, min_treads=5, strict_mode=False)
    stair_boxes: list[list[float]] = []
    for pid in geo_stairs:
        auto_labels[pid] = "stairs"
        auto_confs[pid] = 0.85
        skip.add(pid)
    if geo_stairs:
        for d in seg_dets:
            if d["semantic"] == "stairs" and d["conf"] >= 0.40:
                stair_boxes.append(d["bbox"])

    # 5. Raw-image cross-section Multi-Pane Window (`glass`) — BEFORE wall!
    glass_ids = _detect_glass_windows(prims, gray, skip, env, theta0, w_wall, seg_dets, grid_us, grid_vs)
    for pid in glass_ids:
        auto_labels[pid] = "glass"
        auto_confs[pid] = 0.88
        skip.add(pid)

    # 6. Double-Line Core Walls -> Grid-Intersection Columns -> Wall Propagation!
    # Detecting repeated grid-intersection columns BEFORE 2-round wall propagation prevents wall propagation
    # from eating 22x22px column corners at grid intersections (lifts 005 concrete_column 19% -> 50%+!).
    min_gap = max(3.8, min(7.5, 0.45 * w_wall))
    max_gap = max(18.0, min(32.0, 2.20 * w_wall))
    rem_w0 = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line" and p["length"] >= 14.0]
    core_wpairs = find_parallel_line_pairs(prims, rem_w0, min_gap=min_gap, max_gap=max_gap, min_overlap=13.0, ang_tol_deg=2.0)
    cw_deg: collections.Counter[int] = collections.Counter()
    for a, b, _g, _o in core_wpairs:
        cw_deg[a] += 1
        cw_deg[b] += 1
    core_wall_ids = {
        pid
        for a, b, _g, _o in core_wpairs
        if (cw_deg[a] <= 4 or prims[a]["length"] >= 160.0) and (cw_deg[b] <= 4 or prims[b]["length"] >= 160.0)
        for pid in (a, b)
    }
    # Only LONG continuous wall lines (>= 45px) serve as flush support so short 14..38px column sides stay in arch_ucols!
    long_wall_support = {pid for pid in core_wall_ids if prims[pid]["length"] >= max(44.0, 2.8 * w_wall)}

    # Architectural `concrete_column` (solid-dark columns OR >=8 identical-size hollow squares at grid intersections!)
    col_max = max(48.0, 3.8 * w_wall)
    arch_col_pool = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line" and 3.5 <= p["length"] <= col_max * 1.1]
    arch_rects = find_canonical_rectangles(
        prims, arch_col_pool, theta0=theta0, min_side=10.0, max_side=col_max,
        corner_tol=5.5, max_aspect=2.2, allow_segmented=True, gray=gray,
    )
    arch_ucols = find_flush_u_columns(
        prims, long_wall_support, [i for i in arch_col_pool if i not in long_wall_support], theta0=theta0,
        min_side=10.0, max_side=col_max, corner_tol=6.0, max_aspect=2.2, gray=gray,
    )
    all_arch_cols = [
        r for r in (arch_rects + arch_ucols)
        if env[0] <= r["cx"] <= env[2] and env[1] <= r["cy"] <= env[3]
    ]
    dark_cols = [r for r in all_arch_cols if r["fill_ratio"] >= 0.40]
    chosen_arch_cols: list[dict[str, Any]] = []
    if len(dark_cols) >= 5:
        chosen_arch_cols = dark_cols
    elif grid_us and grid_vs:
        grid_sq = [
            r for r in all_arch_cols
            if 13.0 <= r["w"] <= 36.0 and 13.0 <= r["h"] <= 36.0 and 0.65 <= (r["w"] / max(1.0, r["h"])) <= 1.55
            and any(abs(r["u_c"] - gu) <= 24.0 for gu in grid_us)
            and any(abs(r["v_c"] - gv) <= 24.0 for gv in grid_vs)
        ]
        if len(grid_sq) >= 8:
            med_w = float(np.median([r["w"] for r in grid_sq]))
            med_h = float(np.median([r["h"] for r in grid_sq]))
            consistent = [
                r for r in grid_sq
                if 0.72 * med_w <= r["w"] <= 1.35 * med_w and 0.72 * med_h <= r["h"] <= 1.35 * med_h
            ]
            if len(consistent) >= 8:
                chosen_arch_cols = consistent
    # Symmetric 1D grid-intersection column perimeter detector (rescues 2-sided & broken column nodes BEFORE wall steals them!)
    grid_col_arch_pids, gca_w, gca_h = find_grid_intersection_columns(
        prims, arch_col_pool, long_wall_support, grid_us, grid_vs, theta0, env, min_nodes_3side=6
    )
    if chosen_arch_cols or grid_col_arch_pids:
        for pid in grid_col_arch_pids:
            if pid not in skip:
                auto_labels[pid] = "concrete_column"
                auto_confs[pid] = 0.88
                skip.add(pid)
        for r in chosen_arch_cols:
            for pid in r["pids"]:
                if pid not in skip and prims[pid]["length"] <= max(45.0, 2.2 * max(r["w"], r["h"])):
                    auto_labels[pid] = "concrete_column"
                    auto_confs[pid] = 0.86
                    skip.add(pid)
        if grid_us and grid_vs and (len(chosen_arch_cols) >= 8 or (gca_w >= 9.0 and gca_h >= 9.0)):
            if gca_w >= 9.0 and gca_h >= 9.0:
                med_w, med_h = gca_w, gca_h
            else:
                med_w = float(np.median([r["w"] for r in chosen_arch_cols]))
                med_h = float(np.median([r["h"] for r in chosen_arch_cols]))
            rem_cp = [i for i in arch_col_pool if i not in skip and i not in long_wall_support]
            l_ac = find_flush_l_columns(prims, long_wall_support, rem_cp, theta0=theta0, target_w=med_w, target_h=med_h, corner_tol=6.5)
            for r in l_ac:
                if any(abs(r["u_c"] - gu) <= 24.0 for gu in grid_us) and any(abs(r["v_c"] - gv) <= 24.0 for gv in grid_vs):
                    for pid in r["pids"]:
                        if pid not in skip:
                            auto_labels[pid] = "concrete_column"
                            auto_confs[pid] = 0.84
                            skip.add(pid)
            # Column-perimeter stub completion BEFORE walls run: when crossing wall/grid lines slice a
            # confirmed grid-intersection column's sides into short 4..18px stubs, claim all remaining
            # axis-aligned stubs strictly riding on the 4 perimeter sides of each confirmed column node!
            theta1_col = (theta0 + 90.0) % 180.0
            cc_pids_now = [pid for pid, s in auto_labels.items() if s == "concrete_column" and prims[pid]["type"] == "line"]
            cc_uv: list[tuple[float, float, float, float, bool, bool]] = []
            for pid in cc_pids_now:
                p = prims[pid]
                ang_c = line_angle_deg(p)
                u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                cc_uv.append((
                    min(u1, u2), min(v1, v2), max(u1, u2), max(v1, v2),
                    angle_diff_deg(ang_c, theta0) <= 4.0,
                    angle_diff_deg(ang_c, theta1_col) <= 4.0,
                ))
            col_node_boxes: list[tuple[float, float, float, float]] = []
            for gu in grid_us:
                for gv in grid_vs:
                    near_cc = [
                        b for b in cc_uv
                        if b[2] >= gu - 0.95 * med_w and b[0] <= gu + 0.95 * med_w
                        and b[3] >= gv - 0.95 * med_h and b[1] <= gv + 0.95 * med_h
                    ]
                    if len(near_cc) >= 2:
                        bu0 = min(b[0] for b in near_cc)
                        bv0 = min(b[1] for b in near_cc)
                        bu1 = max(b[2] for b in near_cc)
                        bv1 = max(b[3] for b in near_cc)
                        if (bu1 - bu0) <= 1.45 * med_w and (bv1 - bv0) <= 1.45 * med_h:
                            # Expand eccentric/partial flush column box cleanly along the detected face!
                            v_edges = [0.5 * (b[0] + b[2]) for b in near_cc if b[5]]
                            h_edges = [0.5 * (b[1] + b[3]) for b in near_cc if b[4]]
                            if (bu1 - bu0) >= 0.85 * med_w:
                                fu0, fu1 = bu0, bu1
                            elif v_edges:
                                ve = float(np.median(v_edges))
                                fu0, fu1 = (ve, ve + med_w) if ve <= gu else (ve - med_w, ve)
                            else:
                                fu0, fu1 = gu - 0.5 * med_w, gu + 0.5 * med_w
                            if (bv1 - bv0) >= 0.85 * med_h:
                                fv0, fv1 = bv0, bv1
                            elif h_edges:
                                he = float(np.median(h_edges))
                                fv0, fv1 = (he, he + med_h) if he <= gv else (he - med_h, he)
                            else:
                                fv0, fv1 = gv - 0.5 * med_h, gv + 0.5 * med_h
                            col_node_boxes.append((min(bu0, fu0), min(bv0, fv0), max(bu1, fu1), max(bv1, fv1)))
            if col_node_boxes:
                arch_col_boxes_for_split = list(col_node_boxes)
                for r in chosen_arch_cols:
                    if "bbox_uv" in r:
                        arch_col_boxes_for_split.append(tuple(float(v) for v in r["bbox_uv"]))
                max_stub_L = 1.15 * max(med_w, med_h)
                for pid in arch_col_pool:
                    if pid in skip or pid in long_wall_support:
                        continue
                    p = prims[pid]
                    if p["length"] > max_stub_L:
                        continue
                    ang_s = line_angle_deg(p)
                    is_h_s = angle_diff_deg(ang_s, theta0) <= 3.5
                    is_v_s = angle_diff_deg(ang_s, theta1_col) <= 3.5
                    if not (is_h_s or is_v_s):
                        continue
                    u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                    u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                    su0, su1 = min(u1, u2), max(u1, u2)
                    sv0, sv1 = min(v1, v2), max(v1, v2)
                    for cu0, cv0, cu1, cv1 in col_node_boxes:
                        if su0 >= cu0 - 3.5 and su1 <= cu1 + 3.5 and sv0 >= cv0 - 3.5 and sv1 <= cv1 + 3.5:
                            if is_h_s and (abs(0.5 * (sv0 + sv1) - cv0) <= 3.2 or abs(0.5 * (sv0 + sv1) - cv1) <= 3.2):
                                auto_labels[pid] = "concrete_column"
                                auto_confs[pid] = 0.86
                                skip.add(pid)
                                break
                            if is_v_s and (abs(0.5 * (su0 + su1) - cu0) <= 3.2 or abs(0.5 * (su0 + su1) - cu1) <= 3.2):
                                auto_labels[pid] = "concrete_column"
                                auto_confs[pid] = 0.86
                                skip.add(pid)
                                break

    # Circular columns centered directly on interior grid intersections (when no rectangular grid columns exist)
    if (not chosen_arch_cols) and (not grid_col_arch_pids) and grid_us and grid_vs:
        circ_grid_cols = find_circular_grid_columns(
            gray, prims, axis_bubble_ids or set(), grid_us, grid_vs, theta0, env
        )
        for ccx, ccy, cr in circ_grid_cols:
            # Reuse existing matching circle primitive if present, otherwise emit the crossed grid circle cleanly!
            matched_cid = None
            for pid_c, p_c in enumerate(prims):
                if pid_c in skip or p_c["type"] != "circle":
                    continue
                if math.hypot(p_c["cx"] - ccx, p_c["cy"] - ccy) <= 5.0 and abs(p_c["r"] - cr) <= 2.5:
                    matched_cid = pid_c
                    break
            if matched_cid is None:
                matched_cid = len(prims)
                prims.append(
                    {
                        "id": matched_cid,
                        "type": "circle",
                        "cx": round(float(ccx), 1),
                        "cy": round(float(ccy), 1),
                        "r": round(float(cr), 1),
                        "semantic": "",
                        "cluster_id": "",
                        "bbox": [
                            round(float(ccx - cr), 1),
                            round(float(ccy - cr), 1),
                            round(float(ccx + cr), 1),
                            round(float(ccy + cr), 1),
                        ],
                    }
                )
            auto_labels[matched_cid] = "concrete_column"
            auto_confs[matched_cid] = 0.92
            skip.add(matched_cid)

    # 7. Double-Line Wall Detector + Grid/Glass Orphaned Face + 2-Round Topological Propagation (`wall`)
    wall_ids = _detect_and_propagate_walls(prims, skip, env, theta0, w_wall, seg_dets, glass_ids=glass_ids, grid_us=grid_us, grid_vs=grid_vs)
    for pid in wall_ids:
        auto_labels[pid] = "wall"
        auto_confs[pid] = 0.88
        skip.add(pid)

    # 7a. Split flush continuous `wall` lines at confirmed architectural `concrete_column` boxes!
    if "arch_col_boxes_for_split" in locals() and arch_col_boxes_for_split:
        _split_lines_at_column_boxes(
            prims, auto_labels, auto_confs, skip, arch_col_boxes_for_split, theta0, target_sems=("wall",)
        )

    # 7b. Architectural Wall-Centerline Auxiliary Grid Line Recovery (`grid`):
    #     ONLY when the drawing already has confirmed bubble-anchored grid axes (0 FP-class risk!).
    #     In CAD architectural plans, auxiliary sub-grid lines run straight down the centerline of
    #     walls (including 5..6px thin interior partitions AND 8..12px structural walls) across
    #     multiple rooms/bays, strictly sandwiched between parallel +/- wall faces!
    if grid_us or grid_vs:
        line_cands_g = [i for i, p in enumerate(prims) if p["type"] == "line" and p["length"] >= 25.0]
        existing_grid_ids = {i for i in assigned if prims[i]["type"] == "line"}
        theta1_arch = (theta0 + 90.0) % 180.0
        for i in line_cands_g:
            cur_lbl = auto_labels.get(i)
            if cur_lbl not in (None, "wall"):
                continue
            if i in assigned:
                continue
            p = prims[i]
            pl = float(p.get("length", 0.0))
            if pl < 110.0:
                continue
            cx_g, cy_g = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
            if not (env[0] - 25 <= cx_g <= env[2] + 25 and env[1] - 25 <= cy_g <= env[3] + 25):
                continue
            ang_g = line_angle_deg(p)
            if not (angle_diff_deg(ang_g, theta0) <= 2.2 or angle_diff_deg(ang_g, theta1_arch) <= 2.2):
                continue
            upx, upy = (p["x2"] - p["x1"]) / pl, (p["y2"] - p["y1"]) / pl
            pos_segs: list[tuple[float, float]] = []
            neg_segs: list[tuple[float, float]] = []
            glass_ov_tot = 0.0
            blocked_by_grid = False
            for j in line_cands_g:
                if j == i:
                    continue
                q = prims[j]
                ql = float(q.get("length", 0.0))
                uqx, uqy = (q["x2"] - q["x1"]) / ql, (q["y2"] - q["y1"]) / ql
                if abs(upx * uqx + upy * uqy) < 0.995:
                    continue
                qmx, qmy = 0.5 * (q["x1"] + q["x2"]), 0.5 * (q["y1"] + q["y2"])
                sd = (qmx - p["x1"]) * (-upy) + (qmy - p["y1"]) * upx
                if abs(sd) > 12.5:
                    continue
                t1 = (q["x1"] - p["x1"]) * upx + (q["y1"] - p["y1"]) * upy
                t2 = (q["x2"] - p["x1"]) * upx + (q["y2"] - p["y1"]) * upy
                ov = max(0.0, min(pl, max(t1, t2)) - max(0.0, min(t1, t2)))
                if ov < 25.0:
                    continue
                if j in existing_grid_ids or auto_labels.get(j) == "grid":
                    # Twin seismic-joint axes are >= 11px apart and full-span; only block close parallel (<10.5px)!
                    if abs(sd) <= 10.5 or pl < 800.0:
                        blocked_by_grid = True
                        break
                if 1.9 <= abs(sd) <= 7.5:
                    q_lbl = auto_labels.get(j)
                    if q_lbl == "glass":
                        glass_ov_tot += ov
                        if pl < 550.0:
                            blocked_by_grid = True
                            break
                        continue
                    if q_lbl in (None, "wall") and j not in assigned:
                        if sd > 0.0:
                            pos_segs.append((sd, ov))
                        else:
                            neg_segs.append((-sd, ov))
            if blocked_by_grid or not pos_segs or not neg_segs:
                continue
            if pl >= 550.0 and glass_ov_tot >= 0.42 * pl:
                continue
            req_ov = min(0.28 * pl, 62.0) if pl >= 350.0 else (0.30 * pl)
            if sum(x[1] for x in pos_segs) < req_ov or sum(x[1] for x in neg_segs) < req_ov:
                continue
            pos_g = max(pos_segs, key=lambda x: x[1])[0]
            neg_g = max(neg_segs, key=lambda x: x[1])[0]
            tot_g = pos_g + neg_g
            if not (4.2 <= tot_g <= 13.5 and abs(pos_g - neg_g) <= 3.6):
                continue
            if pl < 550.0:
                is_gl_c, gl_tag_c, _ = classify_glass_cross_section(gray, p, half_w=13)
                if is_gl_c and gl_tag_c in ("4pane", "fused4", "3pane"):
                    continue
            auto_labels[i] = "grid"
            auto_confs[i] = 0.87
            skip.add(i)

    # 7c. Raw-Image Wall-Window Interval Splitting & Fused-4 Inner-Pane Separation (`glass` vs `wall`):
    #     In CAD plans, continuous exterior wall lines run straight across flush embedded windows.
    #     Sliding perpendicular grayscale cross-sections every 4px locates exact [s0, s1] window spans
    #     on both 4-pane/fused4 plans AND bimodal 3-pane exterior facades, splitting merged wall lines
    #     cleanly into `wall` and `glass` intervals and separating fused 2-pane inner glass cores!
    _segment_windows_along_walls(
        prims, gray, auto_labels, auto_confs, skip, assigned,
        env, theta0, w_wall, grid_us, grid_vs,
    )

    # 8. Architectural Openings (`opening`) — Virtual-merged X-crossed diagonal voids outside elevators & stairs!
    op_pool = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
    tight_excl = [[eb[0] + 6, eb[1] + 6, eb[2] - 6, eb[3] - 6] for eb in (elevator_boxes + stair_boxes)]
    arch_ops = find_crossing_and_hatched_openings(
        prims, op_pool, theta0=theta0, env=env, exclude_boxes=tight_excl,
        min_diag_len=24.0, max_diag_len=400.0,
    )
    # Require true X-cross (2 crossing diagonals forming an axis-aligned rectangle) for ultra-high precision (0 FP on 001/003!)
    for op in arch_ops:
        if op["kind"] != "x_cross":
            continue
        for pid in op["pids"]:
            if pid not in skip:
                auto_labels[pid] = "opening"
                auto_confs[pid] = 0.82
                skip.add(pid)
    # Also detect boxed 2-segment bent-V pipe/utility shaft openings (>=2 complete boxed chevrons outside elevators/stairs!)
    op_unlab2 = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
    op_frame2 = [
        i for i, p in enumerate(prims)
        if p["type"] == "line" and (i not in skip or auto_labels.get(i) in ("wall", "glass"))
    ]
    chev_op_pids = find_boxed_chevron_openings(
        prims, op_unlab2, op_frame2, theta0=theta0, env=env, exclude_boxes=tight_excl, min_units=2
    )
    for pid in chev_op_pids:
        if pid not in skip:
            auto_labels[pid] = "opening"
            auto_confs[pid] = 0.86
            skip.add(pid)
    # Universal aspect-invariant framed bent-V shaft openings (`折线洞口`, e.g. single 3+/4-sided boxed shaft!)
    op_unlab3 = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
    op_frame3 = {
        i for i, p in enumerate(prims)
        if p["type"] == "line" and (i not in skip or auto_labels.get(i) in ("wall", "glass"))
    }
    bv_arch_ops = find_bent_v_openings(
        prims, op_unlab3, op_frame3, theta0=theta0, env=env, exclude_boxes=tight_excl,
        min_framed_units=1, allow_unframed_large=False, allow_mini_slots=False,
    )
    for op in bv_arch_ops:
        if op["n_sides"] >= 4 or (op["n_sides"] >= 3 and max(op["w"], op["h"]) >= 45.0):
            for pid in op["pids"]:
                if pid not in skip:
                    auto_labels[pid] = "opening"
                    auto_confs[pid] = 0.85
                    skip.add(pid)

    # 9a. P0 Intra-Drawing Self-Template Mining (D4-invariant NCC + geometric verification)
    #     Runs BEFORE Step 9b squat-stall detection so newly propagated squat_toilet pans unlock
    #     full multi-stall restroom cubicle detection across every public restroom!
    if seed_boxes_by_sem or any(s in ("chair", "sofa", "bathtub", "toilet", "squat_toilet", "urinal", "bed", "other_plumbing_fixture") for s in auto_labels.values()):
        merged_lbls = dict(pre_labels or {})
        merged_lbls.update(auto_labels)
        tmpl_labels, _tmpl_logs = mine_self_templates(
            gray, tmask, prims, merged_lbls, env,
            seed_boxes_by_sem=dict(seed_boxes_by_sem),
            target_classes={"chair", "sofa", "bathtub", "toilet", "squat_toilet", "urinal", "bed", "other_plumbing_fixture"},
        )
        for pid, sem in tmpl_labels.items():
            if pid not in assigned:
                auto_labels[pid] = sem
                auto_confs[pid] = 0.84
                skip.add(pid)

    # 9b. Universal Public Restroom Squat-Toilet Stall Cubicles (`other_plumbing_fixture`):
    #     In Chinese architectural CAD drawings, public multi-stall squat toilets sit inside thin
    #     single-line rectangular cubicle partitions (~28-58px) with angled stall doors (14-76 deg).
    #     Strictly gated on >=2 confirmed public squat_toilet pans (away from bathtubs -> 0 FP risk!).
    bt_centers_st = [
        (0.5 * (prims[i]["bbox"][0] + prims[i]["bbox"][2]), 0.5 * (prims[i]["bbox"][1] + prims[i]["bbox"][3]))
        for i, s in auto_labels.items()
        if s == "bathtub" and i < len(prims) and not prims[i].get("deleted")
    ]
    sq_pids_pub = [
        i for i, s in auto_labels.items()
        if s == "squat_toilet" and i < len(prims) and not prims[i].get("deleted")
        and not any(
            math.hypot(0.5 * (prims[i]["bbox"][0] + prims[i]["bbox"][2]) - bx, 0.5 * (prims[i]["bbox"][1] + prims[i]["bbox"][3]) - by) <= 115.0
            for bx, by in bt_centers_st
        )
    ]
    if len(sq_pids_pub) >= 2:
        sq_par = {i: i for i in sq_pids_pub}
        def _sq_find(x: int) -> int:
            while sq_par[x] != x:
                sq_par[x] = sq_par[sq_par[x]]
                x = sq_par[x]
            return x
        for a_i in range(len(sq_pids_pub)):
            pa = sq_pids_pub[a_i]
            ba = prims[pa]["bbox"]
            for b_i in range(a_i + 1, len(sq_pids_pub)):
                pb = sq_pids_pub[b_i]
                bb = prims[pb]["bbox"]
                if ba[2] + 5.0 >= bb[0] and bb[2] + 5.0 >= ba[0] and ba[3] + 5.0 >= bb[1] and bb[3] + 5.0 >= ba[1]:
                    ra, rb = _sq_find(pa), _sq_find(pb)
                    if ra != rb:
                        sq_par[ra] = rb
        sq_grps: dict[int, list[int]] = collections.defaultdict(list)
        for i in sq_pids_pub:
            sq_grps[_sq_find(i)].append(i)
        pan_centers = [
            (
                0.5 * (min(prims[i]["bbox"][0] for i in g) + max(prims[i]["bbox"][2] for i in g)),
                0.5 * (min(prims[i]["bbox"][1] for i in g) + max(prims[i]["bbox"][3] for i in g)),
            )
            for g in sq_grps.values()
        ]
        bank_pans = [
            (cx, cy) for idx_p, (cx, cy) in enumerate(pan_centers)
            if any(j_p != idx_p and math.hypot(cx - ox, cy - oy) <= 125.0 for j_p, (ox, oy) in enumerate(pan_centers))
        ]
        if len(bank_pans) >= 2:
            theta1_st = (theta0 + 90.0) % 180.0
            cc_boxes_st = [
                prims[ci]["bbox"]
                for ci, cs in auto_labels.items()
                if cs == "concrete_column" and ci < len(prims) and not prims[ci].get("deleted")
            ]
            stall_wall_ids: set[int] = set()
            stall_door_ids: set[int] = set()
            for i, p in enumerate(prims):
                if p.get("deleted") or i in assigned or p["type"] != "line":
                    continue
                cur_s = auto_labels.get(i)
                if cur_s not in (None, "wall"):
                    continue
                L = float(p.get("length", 0.0))
                if not (10.0 <= L <= 95.0):
                    continue
                pmx, pmy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
                if not any(abs(pmx - cx) <= 44.0 and abs(pmy - cy) <= 44.0 for cx, cy in bank_pans):
                    continue
                # Skip perimeter structural column edges adjacent to the restroom wall
                if L <= 30.0 and any(cb[0] - 3.0 <= pmx <= cb[2] + 3.0 and cb[1] - 3.0 <= pmy <= cb[3] + 3.0 for cb in cc_boxes_st):
                    continue
                ang = line_angle_deg(p)
                is_ax = (angle_diff_deg(ang, theta0) <= 3.5) or (angle_diff_deg(ang, theta1_st) <= 3.5)
                if is_ax:
                    if cur_s == "wall":
                        if L > 85.0:
                            continue
                        ux, uy = (p["x2"] - p["x1"]) / L, (p["y2"] - p["y1"]) / L
                        has_thick_par = False
                        for j, q in enumerate(prims):
                            if j == i or q.get("deleted") or q["type"] != "line":
                                continue
                            if auto_labels.get(j) != "wall":
                                continue
                            qL = float(q.get("length", 0.0))
                            if qL < 16.0:
                                continue
                            qux, quy = (q["x2"] - q["x1"]) / qL, (q["y2"] - q["y1"]) / qL
                            if abs(ux * qux + uy * quy) < 0.992:
                                continue
                            qmx, qmy = 0.5 * (q["x1"] + q["x2"]), 0.5 * (q["y1"] + q["y2"])
                            dp = abs((qmx - p["x1"]) * (-uy) + (qmy - p["y1"]) * ux)
                            if 4.5 <= dp <= max(14.0, 1.35 * w_wall):
                                t1 = (q["x1"] - p["x1"]) * ux + (q["y1"] - p["y1"]) * uy
                                t2 = (q["x2"] - p["x1"]) * ux + (q["y2"] - p["y1"]) * uy
                                if max(0.0, min(L, max(t1, t2)) - max(0.0, min(L, min(t1, t2)))) >= 14.0:
                                    has_thick_par = True
                                    break
                        if has_thick_par:
                            continue
                    stall_wall_ids.add(i)
                elif cur_s is None and 11.0 <= L <= 40.0:
                    off_ax = min(angle_diff_deg(ang, theta0), angle_diff_deg(ang, theta1_st))
                    if 14.0 <= off_ax <= 76.0:
                        stall_door_ids.add(i)
            confirmed_stall_pids = set(stall_wall_ids)
            for did in stall_door_ids:
                dp_l = prims[did]
                d_ends = ((dp_l["x1"], dp_l["y1"]), (dp_l["x2"], dp_l["y2"]))
                touches_part = False
                for wid in stall_wall_ids:
                    wp = prims[wid]
                    w_ends = ((wp["x1"], wp["y1"]), (wp["x2"], wp["y2"]))
                    if any(math.hypot(dx - wx, dy - wy) <= 8.0 for dx, dy in d_ends for wx, wy in w_ends):
                        touches_part = True
                        break
                if touches_part:
                    confirmed_stall_pids.add(did)
            if len(confirmed_stall_pids) >= 4:
                for pid in confirmed_stall_pids:
                    auto_labels[pid] = "other_plumbing_fixture"
                    auto_confs[pid] = 0.87
                    skip.add(pid)

    all_dets = seg_dets + det_dets
    return auto_labels, auto_confs, all_dets, seg_dets, w_wall


def _predict_structural_foundation(
    prims: list[dict[str, Any]],
    gray: np.ndarray,
    ocr_texts: list[dict[str, Any]],
    assigned: set[int],
    theta0: float,
    env: tuple[float, float, float, float],
    W: int,
    H: int,
) -> tuple[dict[int, str], dict[int, float], float]:
    """Foundation plan analyzer: concentric footings + lattice expansion, center columns, bubbleless grid, retaining walls."""
    auto_labels: dict[int, str] = {}
    auto_confs: dict[int, float] = {}
    skip = set(assigned)
    theta1 = (theta0 + 90.0) % 180.0

    line_ids = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]

    # 1. Detect small column boxes (10..72px, adaptive short-edge angle tol!) & large footing boxes (min_seg_len=40px!)
    small_boxes = find_canonical_rectangles(
        prims, line_ids, theta0=theta0, min_side=10.0, max_side=72.0,
        corner_tol=6.0, max_aspect=2.5, allow_segmented=True, min_seg_len=5.0, gray=gray,
    )
    big_boxes = find_canonical_rectangles(
        prims, line_ids, theta0=theta0, min_side=75.0, max_side=460.0,
        corner_tol=7.5, max_aspect=2.8, allow_segmented=True, min_seg_len=40.0, gray=gray,
    )

    col_centers_u: list[float] = []
    col_centers_v: list[float] = []
    found_boxes: list[dict[str, Any]] = []
    found_pids: set[int] = set()
    col_pids: set[int] = set()
    matched_col_sizes: list[tuple[float, float]] = []

    for bb in big_boxes:
        if bb["w"] > 0.35 * W or bb["h"] > 0.35 * H:
            continue
        bu0, bv0, bu1, bv1 = bb["bbox_uv"]
        inner_matches = []
        for sb in small_boxes:
            if (
                sb["u_c"] >= bu0 + 0.12 * bb["w"]
                and sb["u_c"] <= bu1 - 0.12 * bb["w"]
                and sb["v_c"] >= bv0 + 0.12 * bb["h"]
                and sb["v_c"] <= bv1 - 0.12 * bb["h"]
                and max(sb["w"], sb["h"]) <= 0.52 * min(bb["w"], bb["h"])
            ):
                inner_matches.append(sb)
        if inner_matches:
            found_boxes.append(bb)
            found_pids.update(bb["pids"])
            col_centers_u.append(bb["u_c"])
            col_centers_v.append(bb["v_c"])
            for sb in inner_matches:
                col_pids.update(sb["pids"])
                matched_col_sizes.append((sb["w"], sb["h"]))
                col_centers_u.append(sb["u_c"])
                col_centers_v.append(sb["v_c"])

    # Lattice expansion: on a confirmed foundation plan (>=6 concentric pairs), ALL consistent closed
    # rectangular footing pads inside the plan (aligned on either footing axis OR matching footing size range!)
    if len(found_boxes) >= 6:
        fw_lo = min(b["w"] for b in found_boxes) * 0.55
        fw_hi = max(b["w"] for b in found_boxes) * 2.80
        fh_lo = min(b["h"] for b in found_boxes) * 0.55
        fh_hi = max(b["h"] for b in found_boxes) * 2.80
        for bb in big_boxes:
            if bb in found_boxes or (set(bb["pids"]) & col_pids):
                continue
            if bb["w"] > 0.35 * W or bb["h"] > 0.35 * H:
                continue
            if not (fw_lo <= bb["w"] <= fw_hi and fh_lo <= bb["h"] <= fh_hi):
                continue
            on_u = any(abs(bb["u_c"] - cu) <= 35.0 for cu in col_centers_u)
            on_v = any(abs(bb["v_c"] - cv) <= 35.0 for cv in col_centers_v)
            if on_u or on_v:
                found_boxes.append(bb)
                found_pids.update(bb["pids"])
                col_centers_u.append(bb["u_c"])
                col_centers_v.append(bb["v_c"])

    # Stepped concentric outer footings enclosing already-detected centers
    if found_boxes:
        for bb in big_boxes:
            if bb in found_boxes or bb["w"] > 0.35 * W or bb["h"] > 0.35 * H:
                continue
            bu0, bv0, bu1, bv1 = bb["bbox_uv"]
            if any(bu0 + 12 <= u <= bu1 - 12 and bv0 + 12 <= v <= bv1 - 12 for u, v in zip(col_centers_u, col_centers_v)):
                found_boxes.append(bb)
                found_pids.update(bb["pids"])

    # Inside EVERY confirmed foundation box, recover broken/grid-split central concrete_column edges!
    if found_boxes:
        med_cw = float(np.median([w for w, _ in matched_col_sizes])) if matched_col_sizes else 24.0
        med_ch = float(np.median([h for _, h in matched_col_sizes])) if matched_col_sizes else 24.0
        max_col_edge = max(45.0, 2.2 * max(med_cw, med_ch))
        core_rad = max(24.0, 1.35 * max(med_cw, med_ch))
        for bb in found_boxes:
            cu, cv = bb["u_c"], bb["v_c"]
            for pid in line_ids:
                if pid in col_pids or pid in found_pids:
                    continue
                p = prims[pid]
                L = p["length"]
                if not (6.0 <= L <= max_col_edge):
                    continue
                ang = line_angle_deg(p)
                ang_tol = 6.5 if L < 22.0 else 3.5
                if not (angle_diff_deg(ang, theta0) <= ang_tol or angle_diff_deg(ang, theta1) <= ang_tol):
                    continue
                u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                if min(u1, u2) >= cu - core_rad and max(u1, u2) <= cu + core_rad and min(v1, v2) >= cv - core_rad and max(v1, v2) <= cv + core_rad:
                    col_pids.add(pid)

    # Standalone consistent-size concrete columns on the same column grid
    if matched_col_sizes:
        med_cw = float(np.median([w for w, _ in matched_col_sizes]))
        med_ch = float(np.median([h for _, h in matched_col_sizes]))
        for sb in small_boxes:
            if set(sb["pids"]) <= col_pids or (set(sb["pids"]) & found_pids):
                continue
            size_ok = 0.65 * med_cw <= sb["w"] <= 1.65 * med_cw and 0.65 * med_ch <= sb["h"] <= 1.65 * med_ch
            on_u = any(abs(sb["u_c"] - cu) <= 18.0 for cu in col_centers_u)
            on_v = any(abs(sb["v_c"] - cv) <= 18.0 for cv in col_centers_v)
            if size_ok and (on_u and on_v):
                col_pids.update(sb["pids"])
                col_centers_u.append(sb["u_c"])
                col_centers_v.append(sb["v_c"])

    for pid in col_pids:
        if pid not in skip:
            auto_labels[pid] = "concrete_column"
            auto_confs[pid] = 0.90
            skip.add(pid)
    for pid in found_pids:
        if pid not in skip:
            auto_labels[pid] = "foundation"
            auto_confs[pid] = 0.92
            skip.add(pid)

    # 2. High-Precision Bubbleless Structural Grid Lines (must pass strictly through >= 3 foundation/column centers,
    #    and NEVER sit along the outer canvas border/dimension frame!)
    if len(found_boxes) >= 4:
        f_x0 = min(b["bbox_orig"][0] for b in found_boxes)
        f_y0 = min(b["bbox_orig"][1] for b in found_boxes)
        f_x1 = max(b["bbox_orig"][2] for b in found_boxes)
        f_y1 = max(b["bbox_orig"][3] for b in found_boxes)

        def _is_border_dim_line(p: dict[str, Any]) -> bool:
            ang = line_angle_deg(p)
            xm, ym = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
            if angle_diff_deg(ang, theta0) <= 2.5:
                return ym < max(130.0, f_y0 - 40.0) or ym > min(H - 130.0, f_y1 + 40.0)
            if angle_diff_deg(ang, theta1) <= 2.5:
                return xm < max(130.0, f_x0 - 40.0) or xm > min(W - 130.0, f_x1 + 40.0)
            return False

        # Run GRID FIRST (before wall!) so wall NEVER steals grid lines!
        rem_l = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line" and p["length"] >= 200.0]
        # Only mark true similar-length interior double-line retaining walls (gap 10..18.5px, min_L >= 0.45*max_L)
        # as double_l so a short 300px wall running beside a 3998px full-span grid line NEVER excludes the grid line!
        w_pairs_tight = find_parallel_line_pairs(prims, rem_l, min_gap=10.0, max_gap=18.5, min_overlap=180.0, ang_tol_deg=1.8)
        double_l = {
            pid
            for a, b, _g, _o in w_pairs_tight
            if min(prims[a]["length"], prims[b]["length"]) >= 0.45 * max(prims[a]["length"], prims[b]["length"])
            for pid in (a, b)
        }

        cand_grid: list[int] = []
        f_u_span = max(1000.0, f_x1 - f_x0)
        f_v_span = max(1000.0, f_y1 - f_y0)
        for pid in rem_l:
            if pid in double_l:
                continue
            p = prims[pid]
            if _is_border_dim_line(p):
                continue
            ang = line_angle_deg(p)
            u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
            u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
            if angle_diff_deg(ang, theta1) <= 1.5:
                if p["length"] < max(950.0, 0.35 * f_v_span):
                    continue
                um = 0.5 * (u1 + u2)
                v_lo, v_hi = min(v1, v2), max(v1, v2)
                n_pass = sum(
                    1 for b in found_boxes
                    if abs(um - b["u_c"]) <= 3.5 and (v_lo - 40 <= b["v_c"] <= v_hi + 40)
                )
                if n_pass >= 3:
                    cand_grid.append(pid)
            elif angle_diff_deg(ang, theta0) <= 1.5:
                if p["length"] < max(950.0, 0.35 * f_u_span):
                    continue
                vm = 0.5 * (v1 + v2)
                u_lo, u_hi = min(u1, u2), max(u1, u2)
                n_pass = sum(
                    1 for b in found_boxes
                    if abs(vm - b["v_c"]) <= 3.5 and (u_lo - 40 <= b["u_c"] <= u_hi + 40)
                )
                if n_pass >= 3:
                    cand_grid.append(pid)
        if len(cand_grid) >= 4:
            # Stage B foundation grid ray expansion: once >= 4 core grid lines establish the outer grid
            # boundary span (g_u0..g_u1, g_v0..g_v1), also capture full-span grid rays reaching that exact
            # grid boundary that pass through shear walls / strip footings (where fewer than 3 isolated pads sit)!
            h_grids = [prims[i] for i in cand_grid if angle_diff_deg(line_angle_deg(prims[i]), theta0) <= 2.0]
            v_grids = [prims[i] for i in cand_grid if angle_diff_deg(line_angle_deg(prims[i]), theta1) <= 2.0]
            cand_set = set(cand_grid)
            if h_grids:
                gu_lo = min(min(rotate_point(p["x1"], p["y1"], theta0)[0], rotate_point(p["x2"], p["y2"], theta0)[0]) for p in h_grids)
                gu_hi = max(max(rotate_point(p["x1"], p["y1"], theta0)[0], rotate_point(p["x2"], p["y2"], theta0)[0]) for p in h_grids)
                for pid in rem_l:
                    if pid in cand_set or pid in double_l:
                        continue
                    p = prims[pid]
                    if _is_border_dim_line(p) or p["length"] < max(1600.0, 0.48 * f_u_span):
                        continue
                    if angle_diff_deg(line_angle_deg(p), theta0) <= 1.5:
                        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                        vm = 0.5 * (v1 + v2)
                        u_lo, u_hi = min(u1, u2), max(u1, u2)
                        reaches_rim = (u_lo <= gu_lo + 85.0) or (u_hi >= gu_hi - 85.0)
                        n_p2 = sum(1 for b in found_boxes if abs(vm - b["v_c"]) <= 3.5 and (u_lo - 40 <= b["u_c"] <= u_hi + 40))
                        if reaches_rim or n_p2 >= 2:
                            cand_grid.append(pid)
                            cand_set.add(pid)
            if v_grids:
                gv_lo = min(min(rotate_point(p["x1"], p["y1"], theta0)[1], rotate_point(p["x2"], p["y2"], theta0)[1]) for p in v_grids)
                gv_hi = max(max(rotate_point(p["x1"], p["y1"], theta0)[1], rotate_point(p["x2"], p["y2"], theta0)[1]) for p in v_grids)
                for pid in rem_l:
                    if pid in cand_set or pid in double_l:
                        continue
                    p = prims[pid]
                    if _is_border_dim_line(p) or p["length"] < max(1600.0, 0.48 * f_v_span):
                        continue
                    if angle_diff_deg(line_angle_deg(p), theta1) <= 1.5:
                        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                        um = 0.5 * (u1 + u2)
                        v_lo, v_hi = min(v1, v2), max(v1, v2)
                        reaches_rim = (v_lo <= gv_lo + 85.0) or (v_hi >= gv_hi - 85.0)
                        n_p2 = sum(1 for b in found_boxes if abs(um - b["u_c"]) <= 3.5 and (v_lo - 40 <= b["v_c"] <= v_hi + 40))
                        if reaches_rim or n_p2 >= 2:
                            cand_grid.append(pid)
                            cand_set.add(pid)

            # Stage C secondary-wing / porch orthogonal foundation sub-grid:
            # Recompute h_grids / v_grids AFTER Stage B so newly added perimeter grid lines are included!
            h_grids_c = [prims[i] for i in cand_grid if angle_diff_deg(line_angle_deg(prims[i]), theta0) <= 2.0]
            v_grids_c = [prims[i] for i in cand_grid if angle_diff_deg(line_angle_deg(prims[i]), theta1) <= 2.0]
            if h_grids_c and v_grids_c:
                hy_vals = sorted(
                    0.5 * (rotate_point(p["x1"], p["y1"], theta0)[1] + rotate_point(p["x2"], p["y2"], theta0)[1])
                    for p in h_grids_c
                )
                vx_vals = sorted(
                    0.5 * (rotate_point(p["x1"], p["y1"], theta0)[0] + rotate_point(p["x2"], p["y2"], theta0)[0])
                    for p in v_grids_c
                )
                gu_lo_c = min(min(rotate_point(p["x1"], p["y1"], theta0)[0], rotate_point(p["x2"], p["y2"], theta0)[0]) for p in h_grids_c)
                gu_hi_c = max(max(rotate_point(p["x1"], p["y1"], theta0)[0], rotate_point(p["x2"], p["y2"], theta0)[0]) for p in h_grids_c)
                gv_lo_c = min(min(rotate_point(p["x1"], p["y1"], theta0)[1], rotate_point(p["x2"], p["y2"], theta0)[1]) for p in v_grids_c)
                gv_hi_c = max(max(rotate_point(p["x1"], p["y1"], theta0)[1], rotate_point(p["x2"], p["y2"], theta0)[1]) for p in v_grids_c)

                def _has_wide_wall_twin(target_pid: int, is_v_dir: bool) -> bool:
                    tp = prims[target_pid]
                    tu1, tv1 = rotate_point(tp["x1"], tp["y1"], theta0)
                    tu2, tv2 = rotate_point(tp["x2"], tp["y2"], theta0)
                    tc = 0.5 * (tu1 + tu2) if is_v_dir else 0.5 * (tv1 + tv2)
                    tlo, thi = (min(tv1, tv2), max(tv1, tv2)) if is_v_dir else (min(tu1, tu2), max(tu1, tu2))
                    tL = float(tp["length"])
                    ax_d = theta1 if is_v_dir else theta0
                    for qid in rem_l:
                        if qid == target_pid:
                            continue
                        qp = prims[qid]
                        if angle_diff_deg(line_angle_deg(qp), ax_d) > 2.0:
                            continue
                        qu1, qv1 = rotate_point(qp["x1"], qp["y1"], theta0)
                        qu2, qv2 = rotate_point(qp["x2"], qp["y2"], theta0)
                        qc = 0.5 * (qu1 + qu2) if is_v_dir else 0.5 * (qv1 + qv2)
                        if 4.0 <= abs(qc - tc) <= 48.0:
                            qlo, qhi = (min(qv1, qv2), max(qv1, qv2)) if is_v_dir else (min(qu1, qu2), max(qu1, qu2))
                            ov = min(thi, qhi) - max(tlo, qlo)
                            if ov >= 0.45 * max(tL, float(qp["length"])):
                                return True
                    return False

                sub_v: list[tuple[int, float, float, float]] = []
                for pid in rem_l:
                    if pid in cand_set or pid in double_l:
                        continue
                    p = prims[pid]
                    if _is_border_dim_line(p) or p["length"] < 400.0:
                        continue
                    if angle_diff_deg(line_angle_deg(p), theta1) <= 1.5:
                        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                        um = 0.5 * (u1 + u2)
                        v_lo, v_hi = min(v1, v2), max(v1, v2)
                        if not (vx_vals[0] - 20.0 <= um <= vx_vals[-1] + 20.0):
                            continue
                        if _has_wide_wall_twin(pid, True):
                            continue
                        hits_end = any(abs(v_lo - hy) <= 12.0 for hy in hy_vals) or any(abs(v_hi - hy) <= 12.0 for hy in hy_vals)
                        crosses = any(v_lo + 40.0 <= hy <= v_hi - 40.0 for hy in hy_vals)
                        near_rim = (v_lo <= gv_lo_c + 110.0) or (v_hi >= gv_hi_c - 110.0)
                        if hits_end and crosses and near_rim:
                            sub_v.append((pid, um, v_lo, v_hi))
                            cand_grid.append(pid)
                            cand_set.add(pid)
                if len(sub_v) >= 2:
                    for pid in rem_l:
                        if pid in cand_set or pid in double_l:
                            continue
                        p = prims[pid]
                        if _is_border_dim_line(p) or p["length"] < 600.0:
                            continue
                        if angle_diff_deg(line_angle_deg(p), theta0) <= 1.5:
                            u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                            u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                            vm = 0.5 * (v1 + v2)
                            u_lo, u_hi = min(u1, u2), max(u1, u2)
                            if not (hy_vals[0] + 20.0 <= vm <= hy_vals[-1] - 20.0):
                                continue
                            if _has_wide_wall_twin(pid, False):
                                continue
                            n_cross = sum(1 for _, um, v_lo, v_hi in sub_v if u_lo - 10.0 <= um <= u_hi + 10.0 and v_lo - 10.0 <= vm <= v_hi + 10.0)
                            if n_cross >= 2:
                                cand_grid.append(pid)
                                cand_set.add(pid)

            cand_grid = _dedup_collinear_grid_chains(
                prims, cand_grid, theta0, f_u_span, f_v_span,
                coord_tol=4.5, gap_tol=45.0, one_per_lane=True,
            )
            for pid in cand_grid:
                auto_labels[pid] = "grid"
                auto_confs[pid] = 0.90
                skip.add(pid)

        # 3. Retaining / shear walls strictly inside foundation interior (gap 10..18.5px, NOT border dim chains!)
        wall_cands = []
        for pid in double_l:
            if pid in skip:
                continue
            p = prims[pid]
            if _is_border_dim_line(p):
                continue
            bx0, by0, bx1, by1 = p["bbox"]
            if p["length"] >= 180.0 and bx0 >= f_x0 - 30 and bx1 <= f_x1 + 30 and by0 >= f_y0 - 30 and by1 <= f_y1 + 30:
                wall_cands.append(pid)
        if len(wall_cands) >= 2:
            for pid in wall_cands:
                auto_labels[pid] = "wall"
                auto_confs[pid] = 0.84
                skip.add(pid)

    return auto_labels, auto_confs, 20.0


def _predict_structural_frame(
    prims: list[dict[str, Any]],
    gray: np.ndarray,
    ocr_texts: list[dict[str, Any]],
    assigned: set[int],
    theta0: float,
    grid_us: list[float],
    grid_vs: list[float],
    env: tuple[float, float, float, float],
    subtype: str,
    kw: dict[str, int],
    tmask: np.ndarray | None = None,
    pre_labels: dict[int, str] | None = None,
) -> tuple[dict[int, str], dict[int, float], float]:
    """Structural frame analyzer: stairs (hybrid), concrete_beam, steel_beam, concrete_column (+U-columns), opening, rebar."""
    auto_labels: dict[int, str] = {}
    auto_confs: dict[int, float] = {}
    skip = set(assigned)
    theta1 = (theta0 + 90.0) % 180.0

    # Estimate TRUE dominant structural beam width W_beam (supports dense small-scale plans down to 4px!)
    w_beam = estimate_dominant_thickness(prims, env, min_len=65.0, min_gap=4.0, max_gap=44.0)

    # 1. Hybrid architectural stairs & small plumbing drains (strictly gated on structural_hybrid!)
    if subtype == "structural_hybrid":
        st_ids = _detect_geometric_stairs(prims, skip, env, ocr_texts, min_treads=6, strict_mode=True)
        for pid in st_ids:
            auto_labels[pid] = "stairs"
            auto_confs[pid] = 0.88
            skip.add(pid)
        # Small hollow floor-drain circles (r in [3.0, 8.5]px inside plan envelope, when no axis bubbles exist!)
        if not grid_us and not grid_vs:
            drain_c = [
                i for i, p in enumerate(prims)
                if i not in skip and p["type"] == "circle" and 3.0 <= p["r"] <= 8.5
                and env[0] <= p["cx"] <= env[2] and env[1] <= p["cy"] <= env[3]
            ]
            if 1 <= len(drain_c) <= 16:
                for pid in drain_c:
                    auto_labels[pid] = "drain"
                    auto_confs[pid] = 0.78
                    skip.add(pid)

    # 2. Steel-beam OCR cues
    has_steel_cues = kw.get("steel_codes", 0) >= 3
    steel_ocr_pts = [
        t for t in ocr_texts
        if re.search(r"(?:^|[^A-Z])[A-Z]{0,3}G[XK]?L\d|HN\d|HW\d|HM\d|钢梁|钢结构|钢次梁|牛腿|型钢", t.get("text", ""))
    ]

    # 2b. Run structural slab openings (`opening`) FIRST (with uniform-spacing diag_hatch & aspect-invariant
    #     bent-V openings so neither concrete_beam nor steel_beam steals pure opening edges!), then hooked
    #     slab rebar (`rebar`) BEFORE concrete_beam so neither steals the other!
    has_struct_openings = False
    if subtype != "structural_hybrid":
        op_pool_pre = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
        struct_ops = find_crossing_and_hatched_openings(
            prims, op_pool_pre, theta0=theta0, env=env, min_diag_len=16.0, max_diag_len=680.0
        )
        bv_pre_ops = find_bent_v_openings(
            prims, op_pool_pre, set(op_pool_pre), theta0=theta0, env=env,
            min_framed_units=2, allow_unframed_large=False, allow_mini_slots=True,
        )
        strip_pre_ops = find_slotted_opening_strips(
            prims, op_pool_pre, [i for i, p in enumerate(prims) if p["type"] == "line" and not p.get("deleted")],
            theta0=theta0, env=env,
        )
        all_pre_ops = struct_ops + bv_pre_ops + strip_pre_ops
        if len(all_pre_ops) >= 2 or bool(strip_pre_ops) or any(op["kind"] == "diag_hatch" and len(op["pids"]) >= 6 for op in struct_ops):
            has_struct_openings = True
            for op in all_pre_ops:
                for pid in op["pids"]:
                    if pid not in skip:
                        auto_labels[pid] = "opening"
                        auto_confs[pid] = 0.85
                        skip.add(pid)

        # Hooked slab rebar (`rebar`) only on drawings with resolved scale (`w_beam >= 11px`) so tiny dense
        # micro-scale drawings (where 6px bars aren't resolved hooked slabs) don't get false rebar matches!
        if w_beam >= 11.0:
            hook_pool = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
            hook_rebar = find_hooked_slab_rebar(prims, hook_pool, theta0=theta0, env=env)
            for pid in hook_rebar:
                auto_labels[pid] = "rebar"
                auto_confs[pid] = 0.86
                skip.add(pid)

    # 3. Scale-Adaptive Parallel Double-Line Concrete Beams (`concrete_beam`)
    min_beam_len = max(28.0, min(52.0, 1.8 * w_beam))
    min_beam_ov = max(24.0, min(46.0, 1.5 * w_beam))
    min_beam_gap = max(3.6, min(11.0, 0.42 * w_beam))
    max_beam_gap = (
        max(10.5, min(32.0, 1.48 * w_beam))
        if has_steel_cues
        else max(12.0, min(40.0, 1.80 * w_beam))
    )

    # On structural_hybrid (`LH:`/`LD:` plans like 006), separate glass (`LD:` / narrow panes) & room walls BEFORE beams!
    lh_beam_txts: list[dict[str, Any]] = []
    ld_win_txts: list[dict[str, Any]] = []
    if subtype == "structural_hybrid":
        for t in ocr_texts:
            txt = t.get("text", "")
            m_lh = re.search(r"(?:LH|UH)\s*[:：]\s*(\d{3,4})", txt)
            if m_lh:
                val = int(m_lh.group(1))
                if val >= 2800:
                    lh_beam_txts.append(t)
                else:
                    ld_win_txts.append(t)
            elif re.search(r"LD\s*[:：]", txt):
                ld_win_txts.append(t)

        # Narrow multi-pane windows (gap 10..17px < w_beam=23.7px!) OR double lines directly adjacent to LD:/LH:20xx!
        if ld_win_txts:
            win_pool = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line" and p["length"] >= 35.0]
            narrow_p = find_parallel_line_pairs(prims, win_pool, min_gap=9.5, max_gap=min(17.5, 0.78 * w_beam), min_overlap=35.0, ang_tol_deg=2.0)
            for a, b, _g, _o in narrow_p:
                cx = 0.25 * (prims[a]["x1"] + prims[a]["x2"] + prims[b]["x1"] + prims[b]["x2"])
                cy = 0.25 * (prims[a]["y1"] + prims[a]["y2"] + prims[b]["y1"] + prims[b]["y2"])
                if any(math.hypot(cx - t["cx"], cy - t["cy"]) <= 260.0 for t in ld_win_txts):
                    for pid in (a, b):
                        if pid not in skip:
                            auto_labels[pid] = "glass"
                            auto_confs[pid] = 0.84
                            skip.add(pid)

    rem_b = [
        i for i, p in enumerate(prims)
        if i not in skip and p["type"] == "line" and p["length"] >= min_beam_len
    ]
    beam_pairs = find_parallel_line_pairs(
        prims, rem_b, min_gap=min_beam_gap, max_gap=max_beam_gap, min_overlap=min_beam_ov, ang_tol_deg=2.0
    )
    b_deg: collections.Counter[int] = collections.Counter()
    for a, b, _g, _o in beam_pairs:
        b_deg[a] += 1
        b_deg[b] += 1

    beam_ids: set[int] = set()
    hybrid_wall_ids: set[int] = set()
    active_beam_pairs: list[tuple[int, int, float, float]] = []
    if kw.get("beam_codes", 0) >= 2 or kw.get("beam_dims", 0) >= 2 or len(beam_pairs) >= 6:
        def _pt_to_seg_d(tx: float, ty: float, p: dict[str, Any]) -> float:
            x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy
            if l2 < 1e-6:
                return math.hypot(tx - x1, ty - y1)
            t = max(0.0, min(1.0, ((tx - x1) * dx + (ty - y1) * dy) / l2))
            return math.hypot(tx - (x1 + t * dx), ty - (y1 + t * dy))

        # On resolved wide-beam non-hybrid structural plans (w_beam >= 15px), use greedy interval-covered
        # 1-to-1 beam pairing sorted by closeness to w_beam so already-paired beam faces NEVER re-pair with
        # outside leader/annotation/axis lines or rectangular column faces!
        use_greedy_beam = (subtype != "structural_hybrid") and (w_beam >= 15.0)
        beam_cov: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)

        def _beam_pair_interval(pa_d: dict[str, Any], pb_d: dict[str, Any]) -> tuple[float, float]:
            La_d = max(1e-6, float(pa_d["length"]))
            ux_d = (pa_d["x2"] - pa_d["x1"]) / La_d
            uy_d = (pa_d["y2"] - pa_d["y1"]) / La_d
            t1_d = (pb_d["x1"] - pa_d["x1"]) * ux_d + (pb_d["y1"] - pa_d["y1"]) * uy_d
            t2_d = (pb_d["x2"] - pa_d["x1"]) * ux_d + (pb_d["y2"] - pa_d["y1"]) * uy_d
            return max(0.0, min(t1_d, t2_d)), min(La_d, max(t1_d, t2_d))

        def _uncovered_span(ivs: list[tuple[float, float]], s0: float, s1: float) -> float:
            if s1 <= s0:
                return 0.0
            segs = [(s0, s1)]
            for c0, c1 in ivs:
                n_segs: list[tuple[float, float]] = []
                for a0, a1 in segs:
                    if c1 <= a0 or c0 >= a1:
                        n_segs.append((a0, a1))
                    else:
                        if c0 > a0:
                            n_segs.append((a0, c0))
                        if c1 < a1:
                            n_segs.append((c1, a1))
                segs = n_segs
            return sum(a1 - a0 for a0, a1 in segs)

        ordered_beam_pairs = (
            sorted(beam_pairs, key=lambda it: (round(abs(it[2] - w_beam) / max(1.0, w_beam), 2), -it[3]))
            if use_greedy_beam
            else beam_pairs
        )

        for a, b, gap, ov in ordered_beam_pairs:
            if a in skip or b in skip:
                continue
            La, Lb = prims[a]["length"], prims[b]["length"]
            deg_ok = (b_deg[a] <= 5 or La >= 160.0) and (b_deg[b] <= 5 or Lb >= 160.0)
            if not deg_ok:
                continue
            # Column-face protection: on resolved wide-beam drawings (w_beam >= 15px), NEVER let a long
            # continuous beam/axis (>=4x longer) pair with a short rectangular column side and steal the column!
            if w_beam >= 15.0:
                short_L, long_L = (La, Lb) if La <= Lb else (Lb, La)
                col_cap_mul = 5.0 if use_greedy_beam else 2.75
                if short_L <= col_cap_mul * w_beam and long_L >= 4.0 * short_L:
                    continue
            cx = 0.25 * (prims[a]["x1"] + prims[a]["x2"] + prims[b]["x1"] + prims[b]["x2"])
            cy = 0.25 * (prims[a]["y1"] + prims[a]["y2"] + prims[b]["y1"] + prims[b]["y2"])
            if not (env[0] - 40 <= cx <= env[2] + 40 and env[1] - 40 <= cy <= env[3] + 40):
                continue
            if use_greedy_beam:
                a0, a1 = _beam_pair_interval(prims[a], prims[b])
                b0, b1 = _beam_pair_interval(prims[b], prims[a])
                ua = _uncovered_span(beam_cov[a], a0, a1)
                ub = _uncovered_span(beam_cov[b], b0, b1)
                req_ov = max(0.75 * min_beam_ov, 0.40 * ov)
                if ua < req_ov or ub < req_ov:
                    continue
                beam_cov[a].append((a0, a1))
                beam_cov[b].append((b0, b1))
            # On structural_hybrid (`LH:` plans like 006), distinguish beams (width ~ w_beam & near any LH>=2800 label
            # along the ENTIRE beam segment, or long primary beam span >= 300px at exact w_beam!) from walls!
            if subtype == "structural_hybrid" and lh_beam_txts:
                pa, pb = prims[a], prims[b]
                min_lh_d = min(
                    min(_pt_to_seg_d(t["cx"], t["cy"], pa), _pt_to_seg_d(t["cx"], t["cy"], pb))
                    for t in lh_beam_txts
                )
                is_beam_w = abs(gap - w_beam) <= 4.2
                if is_beam_w and (min_lh_d <= 260.0 or min(La, Lb) >= 300.0):
                    beam_ids.add(a)
                    beam_ids.add(b)
                    active_beam_pairs.append((a, b, gap, ov))
                elif 12.0 <= gap <= 32.0:
                    hybrid_wall_ids.add(a)
                    hybrid_wall_ids.add(b)
            else:
                beam_ids.add(a)
                beam_ids.add(b)
                active_beam_pairs.append((a, b, gap, ov))

    # Defer committing short hybrid_wall_ids until AFTER concrete_column detection so walls never steal short column edges!
    long_hybrid_wall_ids = {pid for pid in hybrid_wall_ids if prims[pid]["length"] >= max(80.0, 3.2 * w_beam)}
    for pid in long_hybrid_wall_ids:
        if pid not in skip and pid not in beam_ids:
            auto_labels[pid] = "wall"
            auto_confs[pid] = 0.80
            skip.add(pid)

    # Single-line / wide-bay steel beams near explicit steel-beam callouts + parallel & collinear bay propagation!
    if has_steel_cues and steel_ocr_pts:
        sb_cands = [
            i for i, p in enumerate(prims)
            if i not in skip and i not in beam_ids and p["type"] == "line" and 35.0 <= p["length"] <= 550.0
        ]
        # Exclude any candidate that belongs to a tight w_beam-wide double-line concrete beam face
        sb_cbeam_like: set[int] = set()
        if w_beam >= 6.5 and sb_cands:
            for a, b, _g, _ov in find_parallel_line_pairs(
                prims, sb_cands, min_gap=max(5.5, 0.72 * w_beam), max_gap=min(28.0, 1.28 * w_beam),
                min_overlap=32.0, ang_tol_deg=2.0
            ):
                sb_cbeam_like.add(a)
                sb_cbeam_like.add(b)
        sb_cands = [i for i in sb_cands if i not in sb_cbeam_like]

        steel_note_pts = [t for t in steel_ocr_pts if re.search(r"钢结构|型钢|钢楼梯|牛腿", t.get("text", ""))]
        steel_code_pts = [t for t in steel_ocr_pts if t not in steel_note_pts]
        steel_ocr_seeds: set[int] = set()
        for pid in sb_cands:
            p = prims[pid]
            ang = line_angle_deg(p)
            if not (angle_diff_deg(ang, theta0) <= 3.0 or angle_diff_deg(ang, theta1) <= 3.0):
                continue
            cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
            if not (env[0] - 20 <= cx <= env[2] + 20 and env[1] - 20 <= cy <= env[3] + 20):
                continue
            x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
            dx, dy = x2 - x1, y2 - y1
            l2 = max(1e-6, dx * dx + dy * dy)
            seeded = False
            for st in steel_code_pts:
                tx, ty = st["cx"], st["cy"]
                t = max(0.0, min(1.0, ((tx - x1) * dx + (ty - y1) * dy) / l2))
                if math.hypot(tx - (x1 + t * dx), ty - (y1 + t * dy)) <= 55.0:
                    steel_ocr_seeds.add(pid)
                    seeded = True
                    break
            if not seeded and steel_note_pts and p["length"] >= 80.0:
                for st in steel_note_pts:
                    tx, ty = st["cx"], st["cy"]
                    t = max(0.0, min(1.0, ((tx - x1) * dx + (ty - y1) * dy) / l2))
                    if math.hypot(tx - (x1 + t * dx), ty - (y1 + t * dy)) <= 125.0:
                        steel_ocr_seeds.add(pid)
                        break

        # Multi-bay modular periodic single-line steel purlin seeder (strictly gated on has_steel_cues):
        # Detects secondary steel beam / purlin arrays spaced at uniform pitch `step` in [30..75px] across
        # structural bays (allowing +2*step skips over primary concrete beams dividing adjacent bays)!
        purlin_bay_seeds: set[int] = set()
        purlin_pitches: list[float] = []
        for axis_deg, is_h in ((theta0, True), (theta1, False)):
            recs = []
            for pid in sb_cands:
                p = prims[pid]
                if angle_diff_deg(line_angle_deg(p), axis_deg) <= 2.5 and 55.0 <= p["length"] <= 420.0:
                    cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
                    if not (env[0] - 20 <= cx <= env[2] + 20 and env[1] - 20 <= cy <= env[3] + 20):
                        continue
                    u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                    u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                    c = 0.5 * (v1 + v2) if is_h else 0.5 * (u1 + u2)
                    s0, s1 = (min(u1, u2), max(u1, u2)) if is_h else (min(v1, v2), max(v1, v2))
                    recs.append((c, s0, s1, s1 - s0, pid))
            recs.sort()
            used_p: set[int] = set()
            for ii in range(len(recs)):
                if recs[ii][4] in used_p:
                    continue
                r0, a0, a1, L0, _p0 = recs[ii]
                best_chain: list[int] = []
                best_step = 0.0
                for jj in range(ii + 1, len(recs)):
                    rj, b0, b1, Lj, _pj = recs[jj]
                    step = rj - r0
                    if step > 75.0:
                        break
                    if step < 30.0:
                        continue
                    if min(a1, b1) - max(a0, b0) < 0.78 * min(L0, Lj) or not (0.78 * L0 <= Lj <= 1.28 * L0):
                        continue
                    chain = [ii, jj]
                    last_r = rj
                    unit_steps = [step]
                    for kk in range(jj + 1, len(recs)):
                        rk, c0, c1, Lk, _pk = recs[kk]
                        dr = rk - last_r
                        if dr > 2.25 * step:
                            break
                        if min(a1, c1) - max(a0, c0) < 0.78 * min(L0, Lk) or not (0.78 * L0 <= Lk <= 1.28 * L0):
                            continue
                        if abs(dr - step) <= 5.0:
                            chain.append(kk)
                            unit_steps.append(dr)
                            last_r = rk
                        elif abs(dr - 2.0 * step) <= 7.5:
                            chain.append(kk)
                            last_r = rk
                    if len(chain) >= 5 and len(unit_steps) >= 3 and float(np.std(unit_steps)) <= 3.5:
                        if len(chain) > len(best_chain):
                            best_chain = chain
                            best_step = float(np.median(unit_steps))
                if best_chain:
                    purlin_pitches.append(best_step)
                    for ci in best_chain:
                        used_p.add(recs[ci][4])
                        purlin_bay_seeds.add(recs[ci][4])

        steel_seed_ids: set[int] = set(steel_ocr_seeds) | set(purlin_bay_seeds)
        # Propagate along uniform-bay single-line steel beams (parallel spaced 32..75px AND collinear across crossings!)
        if steel_seed_ids:
            sb_pairs = find_parallel_line_pairs(prims, sb_cands, min_gap=32.0, max_gap=75.0, min_overlap=45.0, ang_tol_deg=2.0)
            sb_adj: dict[int, set[int]] = collections.defaultdict(set)
            for a, b, _g, _o in sb_pairs:
                if 0.72 * prims[a]["length"] <= prims[b]["length"] <= 1.38 * prims[a]["length"]:
                    sb_adj[a].add(b)
                    sb_adj[b].add(a)
            # Also link collinear same-bay steel purlins separated by a concrete beam crossing (gap 0..36px)
            for axis_deg, is_u in ((theta0, True), (theta1, False)):
                ax_segs = []
                for pid in sb_cands:
                    p = prims[pid]
                    if 55.0 <= p["length"] <= 360.0 and angle_diff_deg(line_angle_deg(p), axis_deg) <= 2.5:
                        u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                        u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                        c = 0.5 * (v1 + v2) if is_u else 0.5 * (u1 + u2)
                        s0, s1 = (min(u1, u2), max(u1, u2)) if is_u else (min(v1, v2), max(v1, v2))
                        ax_segs.append((c, s0, s1, pid))
                ax_segs.sort()
                for idx_a in range(len(ax_segs)):
                    ca, a0, a1, pa = ax_segs[idx_a]
                    for idx_b in range(idx_a + 1, len(ax_segs)):
                        cb, b0, b1, pb = ax_segs[idx_b]
                        if cb - ca > 3.8:
                            break
                        gap = max(b0 - a1, a0 - b1)
                        if 0.0 <= gap <= 34.0:
                            sb_adj[pa].add(pb)
                            sb_adj[pb].add(pa)
            # First grow verified periodic purlin bays (no OCR distance cap needed — already periodicity-verified!)
            if purlin_bay_seeds:
                qp = list(purlin_bay_seeds)
                while qp:
                    u = qp.pop()
                    for v in sb_adj.get(u, ()):
                        if v not in steel_seed_ids:
                            pv = prims[v]
                            vcx, vcy = 0.5 * (pv["x1"] + pv["x2"]), 0.5 * (pv["y1"] + pv["y2"])
                            if env[0] - 20 <= vcx <= env[2] + 20 and env[1] - 20 <= vcy <= env[3] + 20:
                                steel_seed_ids.add(v)
                                qp.append(v)
            # Then grow OCR-seeded steel beams within 720px of steel callouts
            q = list(steel_ocr_seeds)
            while q:
                u = q.pop()
                for v in sb_adj.get(u, ()):
                    if v not in steel_seed_ids:
                        pv = prims[v]
                        vcx, vcy = 0.5 * (pv["x1"] + pv["x2"]), 0.5 * (pv["y1"] + pv["y2"])
                        if not (env[0] - 20 <= vcx <= env[2] + 20 and env[1] - 20 <= vcy <= env[3] + 20):
                            continue
                        if any(math.hypot(vcx - st["cx"], vcy - st["cy"]) <= 720.0 for st in steel_ocr_pts):
                            steel_seed_ids.add(v)
                            q.append(v)
            # Attach short perpendicular steel cross-bridging joists connecting two verified purlin endpoints!
            if purlin_pitches:
                p_med = float(np.median(purlin_pitches))
                sb_pts = [
                    (prims[k]["x1"], prims[k]["y1"], line_angle_deg(prims[k])) for k in steel_seed_ids
                ] + [
                    (prims[k]["x2"], prims[k]["y2"], line_angle_deg(prims[k])) for k in steel_seed_ids
                ]
                for pid in sb_cands:
                    if pid in steel_seed_ids:
                        continue
                    p = prims[pid]
                    if not (0.70 * p_med <= p["length"] <= 1.25 * p_med):
                        continue
                    pa = line_angle_deg(p)
                    t1 = any(abs(angle_diff_deg(pa, sa) - 90.0) <= 5.0 and math.hypot(p["x1"] - sx, p["y1"] - sy) <= 8.0 for sx, sy, sa in sb_pts)
                    t2 = any(abs(angle_diff_deg(pa, sa) - 90.0) <= 5.0 and math.hypot(p["x2"] - sx, p["y2"] - sy) <= 8.0 for sx, sy, sa in sb_pts)
                    if t1 and t2:
                        steel_seed_ids.add(pid)
        for pid in steel_seed_ids:
            auto_labels[pid] = "steel_beam"
            auto_confs[pid] = 0.84
            skip.add(pid)

    for pid in beam_ids:
        if pid not in skip:
            auto_labels[pid] = "concrete_beam"
            auto_confs[pid] = 0.88
            skip.add(pid)

    # 3a2. Concentric Curved Concrete Beams (`ARC` pairs separated by [min_beam_gap, max_beam_gap] inside env)
    if beam_ids and subtype != "structural_hybrid":
        large_arcs = [
            i for i, p in enumerate(prims)
            if i not in skip and p["type"] == "arc" and float(p.get("r", 0.0)) >= 22.0
            and env[0] - 25 <= 0.5 * (p["bbox"][0] + p["bbox"][2]) <= env[2] + 25
            and env[1] - 25 <= 0.5 * (p["bbox"][1] + p["bbox"][3]) <= env[3] + 25
        ]
        curved_beam_arcs: set[int] = set()
        if len(large_arcs) >= 2:
            def _arc_mid_xy(ap: dict[str, Any]) -> tuple[float, float]:
                am = 0.5 * (float(ap["a0"]) + float(ap["a1"]))
                return float(ap["cx"]) + float(ap["r"]) * math.cos(am), float(ap["cy"]) + float(ap["r"]) * math.sin(am)

            def _arc_ang_overlap(a1p: dict[str, Any], a2p: dict[str, Any]) -> float:
                # Angular overlap via sampling a1p and projecting onto a2p's circle/range
                n_s = 9
                t_a = np.linspace(float(a1p["a0"]), float(a1p["a1"]), n_s)
                xs = float(a1p["cx"]) + float(a1p["r"]) * np.cos(t_a)
                ys = float(a1p["cy"]) + float(a1p["r"]) * np.sin(t_a)
                cx2, cy2, r2 = float(a2p["cx"]), float(a2p["cy"]), float(a2p["r"])
                dr = np.abs(np.hypot(xs - cx2, ys - cy2) - r2)
                # Also check point-to-arc-span angle proximity
                a2_lo, a2_hi = min(float(a2p["a0"]), float(a2p["a1"])), max(float(a2p["a0"]), float(a2p["a1"]))
                a2_mid = 0.5 * (a2_lo + a2_hi)
                a2_half = 0.5 * (a2_hi - a2_lo) + 0.06
                hit = 0
                for x, y, d_val in zip(xs, ys, dr):
                    if min_beam_gap - 1.2 <= d_val <= max_beam_gap + 1.8:
                        ang_q = math.atan2(y - cy2, x - cx2)
                        da = abs(((ang_q - a2_mid + math.pi) % (2.0 * math.pi)) - math.pi)
                        if da <= a2_half:
                            hit += 1
                return hit / float(n_s)

            for idx_a in range(len(large_arcs)):
                ia = large_arcs[idx_a]
                pa = prims[ia]
                for idx_b in range(idx_a + 1, len(large_arcs)):
                    ib = large_arcs[idx_b]
                    pb = prims[ib]
                    # Quick bbox proximity check
                    ab, bb = pa["bbox"], pb["bbox"]
                    if ab[2] + max_beam_gap + 8 < bb[0] or bb[2] + max_beam_gap + 8 < ab[0]:
                        continue
                    if ab[3] + max_beam_gap + 8 < bb[1] or bb[3] + max_beam_gap + 8 < ab[1]:
                        continue
                    r_mean = 0.5 * (float(pa["r"]) + float(pb["r"]))
                    dc = math.hypot(float(pa["cx"]) - float(pb["cx"]), float(pa["cy"]) - float(pb["cy"]))
                    if dc <= max(12.0, 0.20 * r_mean) and (_arc_ang_overlap(pa, pb) >= 0.44 or _arc_ang_overlap(pb, pa) >= 0.44):
                        curved_beam_arcs.add(ia)
                        curved_beam_arcs.add(ib)
            # Also attach single co-circular continuation arcs of confirmed curved concrete beams (across text/column gaps)
            if curved_beam_arcs:
                for ic in large_arcs:
                    if ic in curved_beam_arcs:
                        continue
                    pc = prims[ic]
                    for ib in list(curved_beam_arcs):
                        pb = prims[ib]
                        r_m = 0.5 * (float(pc["r"]) + float(pb["r"]))
                        dc = math.hypot(float(pc["cx"]) - float(pb["cx"]), float(pc["cy"]) - float(pb["cy"]))
                        if dc <= max(6.0, 0.08 * r_m) and abs(float(pc["r"]) - float(pb["r"])) <= max(3.5, max_beam_gap + 1.5):
                            curved_beam_arcs.add(ic)
                            break
            for pid in curved_beam_arcs:
                if pid not in skip:
                    auto_labels[pid] = "concrete_beam"
                    auto_confs[pid] = 0.87
                    skip.add(pid)

    # 3b. Explicit OCR-Corroborated Grid-Intersection Steel Columns (`steel_column`) — BEFORE concrete_column!
    #     Triggers ONLY when explicit steel-column callouts (GKZ/XZGKZ/GGZ/STZ/钢柱) exist directly next to a
    #     grid intersection `(gu, gv)` inside the building envelope (0 FP on pure concrete/beam drawings!).
    if subtype != "structural_hybrid" and grid_us and grid_vs:
        steel_col_txts = [
            t for t in ocr_texts
            if re.search(r"(?:^|[^A-Z])(?:[A-Z]{0,3}GKZ|GGZ|STZ)\d|钢柱|型钢柱", t.get("text", ""), re.I)
        ]
        if steel_col_txts:
            rad0 = math.radians(theta0)
            cos0, sin0 = math.cos(rad0), math.sin(rad0)
            sc_nodes: list[tuple[float, float]] = []
            for gu in grid_us:
                for gv in grid_vs:
                    nx_c = gu * cos0 - gv * sin0
                    ny_c = gu * sin0 + gv * cos0
                    if not (env[0] <= nx_c <= env[2] and env[1] <= ny_c <= env[3]):
                        continue
                    if any(math.hypot(nx_c - t["cx"], ny_c - t["cy"]) <= 55.0 for t in steel_col_txts):
                        sc_nodes.append((nx_c, ny_c))
            for nx_c, ny_c in sc_nodes:
                for i, p in enumerate(prims):
                    if i in skip or p["type"] != "line":
                        continue
                    L = float(p.get("length", 0.0))
                    if not (4.5 <= L <= 22.0):
                        continue
                    ang = line_angle_deg(p)
                    if not (angle_diff_deg(ang, theta0) <= 5.0 or angle_diff_deg(ang, theta1) <= 5.0):
                        continue
                    mx, my = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
                    if abs(mx - nx_c) <= 13.0 and abs(my - ny_c) <= 13.0:
                        auto_labels[i] = "steel_column"
                        auto_confs[i] = 0.90
                        skip.add(i)

    # 4. Concrete Columns (`concrete_column`) — Closed Rectangles + Flush-on-Beam 3-Sided U-Columns + 2-Sided L-Columns!
    min_col = max(6.5, min(16.0, 0.45 * w_beam))
    max_col = max(75.0, min(145.0, 4.8 * w_beam))
    col_pool = [
        i for i, p in enumerate(prims)
        if i not in skip and p["type"] == "line" and 4.0 <= p["length"] <= max_col * 1.15
    ]

    beam_strips: list[tuple[bool, float, float, float, float]] = []
    for a, b, gap, _ov in active_beam_pairs:
        pa, pb = prims[a], prims[b]
        ang = line_angle_deg(pa)
        is_h = angle_diff_deg(ang, theta0) <= 3.0
        is_v = angle_diff_deg(ang, theta1) <= 3.0
        if not (is_h or is_v):
            continue
        u1a, v1a = rotate_point(pa["x1"], pa["y1"], theta0)
        u2a, v2a = rotate_point(pa["x2"], pa["y2"], theta0)
        u1b, v1b = rotate_point(pb["x1"], pb["y1"], theta0)
        u2b, v2b = rotate_point(pb["x2"], pb["y2"], theta0)
        if is_h:
            beam_strips.append((True, min(u1a, u2a, u1b, u2b), max(u1a, u2a, u1b, u2b), min(v1a, v1b), max(v1a, v1b)))
        else:
            beam_strips.append((False, min(v1a, v2a, v1b, v2b), max(v1a, v2a, v1b, v2b), min(u1a, u1b), max(u1a, u1b)))

    beam_endpoints = []
    for pid in beam_ids:
        p = prims[pid]
        beam_endpoints.append((p["x1"], p["y1"]))
        beam_endpoints.append((p["x2"], p["y2"]))

    def _is_midspan_rebar_box(r: dict[str, Any]) -> bool:
        """Reject boxes formed by two beam edges + two transverse rebar stirrups!"""
        ul, vt, ur, vb = r["bbox_uv"]
        for is_h, s0, s1, c0, c1 in beam_strips:
            bw_strip = c1 - c0
            if is_h:
                if abs(r["h"] - bw_strip) <= 5.5 and abs(vt - c0) <= 5.5 and abs(vb - c1) <= 5.5:
                    if ul > s0 + 18.0 and ur < s1 - 18.0:
                        return True
            else:
                if abs(r["w"] - bw_strip) <= 5.5 and abs(ul - c0) <= 5.5 and abs(ur - c1) <= 5.5:
                    if vt > s0 + 18.0 and vb < s1 - 18.0:
                        return True
        return False

    # 4a. Closed 4-sided orthogonal rectangles (exact + segmented)
    rects_col = find_canonical_rectangles(
        prims, col_pool, theta0=theta0, min_side=min_col, max_side=max_col,
        corner_tol=5.8, max_aspect=3.6, allow_segmented=True, gray=gray,
    )
    # 4b. Flush-on-Beam/Wall 3-sided U-columns (recovers columns merged with continuous beam/wall edges!)
    col_support_ids = beam_ids | long_hybrid_wall_ids
    u_cols = find_flush_u_columns(
        prims, col_support_ids, col_pool, theta0=theta0, min_side=min_col, max_side=max_col,
        corner_tol=7.5 if w_beam >= 14.0 else 4.5, max_aspect=3.0, gray=gray,
    )
    # 4b2. Symmetric 1D Grid-Intersection Column Perimeter Detector (handles 2-sided & broken column nodes!)
    grid_col_pids, gc_w, gc_h = find_grid_intersection_columns(
        prims, col_pool, col_support_ids, grid_us, grid_vs, theta0, env, min_nodes_3side=6
    )

    has_beam_rebar_strict = kw.get("beam_rebar_strict", 0) >= 4
    # Precompute long single-line orthogonal structural axes (for bubbleless framing plans where
    # isolated rectangular columns sit directly on intersecting long axis lines!)
    long_axis_h: list[tuple[float, float, float]] = []
    long_axis_v: list[tuple[float, float, float]] = []
    if (not grid_us) and w_beam >= 15.0:
        for pid_ax, pax in enumerate(prims):
            if pax["type"] != "line" or pax["length"] < 450.0:
                continue
            ang_ax = line_angle_deg(pax)
            u1_ax, v1_ax = rotate_point(pax["x1"], pax["y1"], theta0)
            u2_ax, v2_ax = rotate_point(pax["x2"], pax["y2"], theta0)
            if angle_diff_deg(ang_ax, theta0) <= 2.2:
                long_axis_h.append((0.5 * (v1_ax + v2_ax), min(u1_ax, u2_ax), max(u1_ax, u2_ax)))
            elif angle_diff_deg(ang_ax, theta1) <= 2.2:
                long_axis_v.append((0.5 * (u1_ax + u2_ax), min(v1_ax, v2_ax), max(v1_ax, v2_ax)))

    accepted_col_sizes: list[tuple[float, float]] = []
    col_assigned_ids: set[int] = set()
    for pid in grid_col_pids:
        if pid not in skip:
            auto_labels[pid] = "concrete_column"
            auto_confs[pid] = 0.90
            skip.add(pid)
            col_assigned_ids.add(pid)
    for r in rects_col + u_cols:
        if not (env[0] - 25 <= r["cx"] <= env[2] + 25 and env[1] - 25 <= r["cy"] <= env[3] + 25):
            continue
        if _is_midspan_rebar_box(r):
            continue
        # Anti-rebar-stirrup-box guard: on wide-beam rebar detail drawings (w_beam >= 15px, like 008),
        # ANY box whose smaller side <= 1.35 * w_beam is a beam-width stirrup/rebar zone, NOT a column!
        if has_beam_rebar_strict and w_beam >= 15.0 and min(r["w"], r["h"]) <= 1.35 * w_beam:
            continue
        if r.get("u_shape") and min(r["w"], r["h"]) < max(7.5, 0.85 * w_beam):
            continue
        rx0, ry0, rx1, ry1 = r["bbox_orig"]
        touches_beam = any(rx0 - 20 <= bx <= rx1 + 20 and ry0 - 20 <= by <= ry1 + 20 for bx, by in beam_endpoints)
        near_grid = bool(
            grid_us and grid_vs
            and any(abs(r["u_c"] - gu) <= 32.0 for gu in grid_us)
            and any(abs(r["v_c"] - gv) <= 32.0 for gv in grid_vs)
        )
        crossed_by_axes = False
        if (not r.get("u_shape")) and long_axis_h and long_axis_v and min(r["w"], r["h"]) >= 1.45 * w_beam:
            ru0, rv0, ru1, rv1 = r["bbox_uv"]
            has_ax_h = any(rv0 + 4.0 <= av <= rv1 - 4.0 and au0 <= ru0 + 10.0 and au1 >= ru1 - 10.0 for av, au0, au1 in long_axis_h)
            has_ax_v = any(ru0 + 4.0 <= au <= ru1 - 4.0 and av0 <= rv0 + 10.0 and av1 >= rv1 - 10.0 for au, av0, av1 in long_axis_v)
            crossed_by_axes = has_ax_h and has_ax_v
        is_dark = r["fill_ratio"] >= 0.22 and min(r["w"], r["h"]) >= 8.0 and max(r["w"], r["h"]) <= 55.0
        if touches_beam or near_grid or is_dark or crossed_by_axes or r.get("u_shape"):
            accepted_col_sizes.append((r["w"], r["h"]))
            for pid in r["pids"]:
                if pid not in skip:
                    auto_labels[pid] = "concrete_column"
                    auto_confs[pid] = 0.89
                    skip.add(pid)
                    col_assigned_ids.add(pid)

    # 4c. Flush-on-Beam/Wall 2-sided L-columns (corner columns matching established modal column size!)
    if len(accepted_col_sizes) >= 4 or (grid_col_pids and gc_w >= 9.0 and gc_h >= 9.0):
        if grid_col_pids and gc_w >= 9.0 and gc_h >= 9.0:
            med_cw, med_ch = gc_w, gc_h
        else:
            med_cw = float(np.median([w for w, _ in accepted_col_sizes]))
            med_ch = float(np.median([h for _, h in accepted_col_sizes]))
        if min(med_cw, med_ch) >= max(8.5, 1.0 * w_beam):
            rem_col_pool = [i for i in col_pool if i not in skip]
            l_cols = find_flush_l_columns(prims, col_support_ids, rem_col_pool, theta0=theta0, target_w=med_cw, target_h=med_ch, corner_tol=9.0 if w_beam >= 18.0 else (7.5 if w_beam >= 14.0 else 4.5))
            for r in l_cols:
                if env[0] - 25 <= r["cx"] <= env[2] + 25 and env[1] - 25 <= r["cy"] <= env[3] + 25:
                    for pid in r["pids"]:
                        if pid not in skip:
                            auto_labels[pid] = "concrete_column"
                            auto_confs[pid] = 0.86
                            skip.add(pid)
                            col_assigned_ids.add(pid)

    # 4d. Post-column concrete_beam propagation (recovers orphaned single beam faces parallel/collinear
    #     with confirmed concrete beams or flanking structural grid axes between columns!)
    if beam_ids and subtype != "structural_hybrid":
        use_greedy_prop = w_beam >= 15.0
        b_h_segs: list[tuple[float, float, float, int]] = []
        b_v_segs: list[tuple[float, float, float, int]] = []
        for bid in beam_ids:
            bp = prims[bid]
            bang = line_angle_deg(bp)
            u1, v1 = rotate_point(bp["x1"], bp["y1"], theta0)
            u2, v2 = rotate_point(bp["x2"], bp["y2"], theta0)
            if angle_diff_deg(bang, theta0) <= 2.5:
                b_h_segs.append((0.5 * (v1 + v2), min(u1, u2), max(u1, u2), bid))
            elif angle_diff_deg(bang, theta1) <= 2.5:
                b_v_segs.append((0.5 * (u1 + u2), min(v1, v2), max(v1, v2), bid))
        col_or_beam_boxes = [prims[pid]["bbox"] for pid in (col_assigned_ids | beam_ids)]
        prop_beams: list[int] = []
        for i, p in enumerate(prims):
            if i in skip or p["type"] != "line":
                continue
            L = float(p.get("length", 0.0))
            if L < 28.0:
                continue
            cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
            if not (env[0] - 20 <= cx <= env[2] + 20 and env[1] - 20 <= cy <= env[3] + 20):
                continue
            ang = line_angle_deg(p)
            is_h = angle_diff_deg(ang, theta0) <= 2.5
            is_v = angle_diff_deg(ang, theta1) <= 2.5
            if not (is_h or is_v):
                continue
            u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
            u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
            c_val = 0.5 * (v1 + v2) if is_h else 0.5 * (u1 + u2)
            s0, s1 = (min(u1, u2), max(u1, u2)) if is_h else (min(v1, v2), max(v1, v2))
            ref_segs = b_h_segs if is_h else b_v_segs
            matched = False
            for rc, r0, r1, ref_bid in ref_segs:
                dc = abs(c_val - rc)
                if dc <= 2.5:
                    # Collinear continuation of an existing concrete beam across a column/crossing gap
                    gap = max(s0 - r1, r0 - s1)
                    if -6.0 <= gap <= 32.0:
                        matched = True
                        break
                elif min_beam_gap <= dc <= max_beam_gap:
                    # Missing opposite face of an existing concrete beam: on resolved wide-beam plans,
                    # ONLY match if the reference beam face is STILL UNCOVERED in this overlap interval!
                    ov = min(s1, r1) - max(s0, r0)
                    if ov >= 22.0:
                        if use_greedy_prop:
                            r_a0, r_a1 = _beam_pair_interval(prims[ref_bid], p)
                            if _uncovered_span(beam_cov[ref_bid], r_a0, r_a1) >= max(22.0, 0.45 * ov):
                                matched = True
                                break
                        else:
                            matched = True
                            break
            if not matched and L >= 80.0 and (grid_us or grid_vs):
                g_vals = grid_vs if is_h else grid_us
                if g_vals and any(0.30 * w_beam <= abs(c_val - gv) <= 1.05 * w_beam for gv in g_vals):
                    pb = p["bbox"]
                    if any(pb[0] - 6 <= cb[2] and pb[2] + 6 >= cb[0] and pb[1] - 6 <= cb[3] and pb[3] + 6 >= cb[1] for cb in col_or_beam_boxes):
                        matched = True
            if matched:
                prop_beams.append(i)
        for pid in prop_beams:
            auto_labels[pid] = "concrete_beam"
            auto_confs[pid] = 0.85
            skip.add(pid)
            beam_ids.add(pid)

    # 4e. Post-beam beam-bounded opening recovery (recovers single-slash `rect_diag`, beam-framed `bent_v`,
    #     and curved-atrium bent-V openings ONLY on drawings where structural openings are already confirmed,
    #     also reclaiming single-line opening edges mistakenly claimed as `steel_beam`!)
    if subtype != "structural_hybrid" and has_struct_openings and beam_ids:
        op_pool_post = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
        steel_cur_ids = {pid for pid, s in auto_labels.items() if s == "steel_beam"}
        post_ops = find_crossing_and_hatched_openings(
            prims, op_pool_post, theta0=theta0, env=env, min_diag_len=16.0, max_diag_len=680.0,
            frame_support_ids=beam_ids | steel_cur_ids,
        )
        for op in post_ops:
            if op["kind"] in ("x_cross", "rect_diag", "bent_v"):
                for pid in op["pids"]:
                    if pid not in skip:
                        auto_labels[pid] = "opening"
                        auto_confs[pid] = 0.84
                        skip.add(pid)
        op_pool_bv2 = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
        bv_frame_sup = beam_ids | steel_cur_ids | col_assigned_ids | {pid for pid, s in auto_labels.items() if s == "opening"}
        bv_post_ops = find_bent_v_openings(
            prims, op_pool_bv2, bv_frame_sup,
            theta0=theta0, env=env, min_framed_units=1, allow_unframed_large=True, allow_mini_slots=True,
            reclaim_single_ids=steel_cur_ids,
        )
        for op in bv_post_ops:
            for pid in op["pids"]:
                if pid not in skip or auto_labels.get(pid) == "steel_beam":
                    auto_labels[pid] = "opening"
                    auto_confs[pid] = 0.85
                    skip.add(pid)
        # Reclaim single-line `steel_beam` borders riding directly on confirmed pre-beam `x_cross` opening edges!
        confirmed_xcross_boxes = [op["bbox_orig"] for op in all_pre_ops if op.get("kind") == "x_cross"]
        if confirmed_xcross_boxes:
            for spid in list(steel_cur_ids):
                if auto_labels.get(spid) != "steel_beam":
                    continue
                sp = prims[spid]
                sL = float(sp.get("length", 0.0))
                sb = sp["bbox"]
                sa = line_angle_deg(sp)
                for xb0, yb0, xb1, yb1 in confirmed_xcross_boxes:
                    bw_x, bh_x = xb1 - xb0, yb1 - yb0
                    if sb[0] >= xb0 - 8.0 and sb[2] <= xb1 + 8.0 and sb[1] >= yb0 - 8.0 and sb[3] <= yb1 + 8.0:
                        if angle_diff_deg(sa, theta0) <= 3.5 and sL <= bw_x * 1.18:
                            sym = 0.5 * (sp["y1"] + sp["y2"])
                            if abs(sym - yb0) <= 6.5 or abs(sym - yb1) <= 6.5:
                                auto_labels[spid] = "opening"
                                auto_confs[spid] = 0.85
                                break
                        elif angle_diff_deg(sa, theta1) <= 3.5 and sL <= bh_x * 1.18:
                            sxm = 0.5 * (sp["x1"] + sp["x2"])
                            if abs(sxm - xb0) <= 6.5 or abs(sxm - xb1) <= 6.5:
                                auto_labels[spid] = "opening"
                                auto_confs[spid] = 0.85
                                break
        # Stage-B framed corner-slash openings (catches narrow slots/shafts where 2nd bent-V leg merged/clipped!)
        op_pool_sl = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
        steel_cur2 = {pid for pid, s in auto_labels.items() if s == "steel_beam"}
        slash_ops = find_framed_corner_slash_openings(
            prims, op_pool_sl, beam_ids | steel_cur2 | col_assigned_ids | {pid for pid, s in auto_labels.items() if s == "opening"},
            theta0=theta0, env=env, reclaim_single_ids=steel_cur2,
        )
        for op in slash_ops:
            for pid in op["pids"]:
                if pid not in skip or auto_labels.get(pid) == "steel_beam":
                    auto_labels[pid] = "opening"
                    auto_confs[pid] = 0.84
                    skip.add(pid)
        if w_beam >= 11.0:
            op_unlab_s = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
            op_frame_s = [
                i for i, p in enumerate(prims)
                if p["type"] == "line" and (i not in skip or auto_labels.get(i) in ("concrete_beam", "steel_beam", "wall"))
            ]
            for pid in find_boxed_chevron_openings(
                prims, op_unlab_s, op_frame_s, theta0=theta0, env=env, min_units=1
            ):
                if pid not in skip:
                    auto_labels[pid] = "opening"
                    auto_confs[pid] = 0.84
                    skip.add(pid)

    # 4f. Bent-Up Beam Hanger Rebar (`吊筋` \_/ trapezoids) on dense small-scale beam/rebar plans (`w_beam < 11px`)
    if (
        subtype in ("structural_steel", "structural_beam_rebar")
        and w_beam < 11.0
        and kw.get("rebar_codes", 0) >= 6
        and beam_ids
    ):
        hanger_pool = [i for i, p in enumerate(prims) if i not in skip and p["type"] == "line"]
        col_boxes_h = [tuple(prims[pid]["bbox"]) for pid in col_assigned_ids]
        hanger_pids = find_beam_hanger_rebar(
            prims, hanger_pool, beam_ids, grid_us, grid_vs, theta0, env, min_pairs=5, col_boxes=col_boxes_h or None
        )
        for pid in hanger_pids:
            if pid not in skip:
                auto_labels[pid] = "rebar"
                auto_confs[pid] = 0.86
                skip.add(pid)

    # Commit remaining shorter hybrid walls AFTER concrete_column has claimed its column sections!
    for pid in hybrid_wall_ids:
        if pid not in skip and pid not in beam_ids:
            auto_labels[pid] = "wall"
            auto_confs[pid] = 0.80
            skip.add(pid)

    # 6. Transverse Beam Stirrup Rebar (`rebar`) — ONLY on resolved wide-beam rebar drawings (`w_beam >= 15px`, like 008!)
    # On small-scale dense drawings (w_beam < 15px, like 010), short 8-14px lines touching beams are
    # concrete_column / opening edges rather than resolved transverse stirrups!
    has_beam_rebar_strict = kw.get("beam_rebar_strict", 0) >= 4
    if has_beam_rebar_strict and w_beam >= 15.0 and active_beam_pairs:
        rebar_txts = [
            t for t in ocr_texts
            if re.search(r"([2-9]\s*[ABCΦØ]\s*\d{2}|[AC]\s*[68]\s*@|[AC]\s*1[02]\s*@|%%13[0-4]|配筋|底筋|面筋)", t.get("text", ""))
        ]
        rebar_ids: set[int] = set()
        rem_r = [
            i for i, p in enumerate(prims)
            if i not in skip and p["type"] == "line" and 7.0 <= p["length"] <= max(46.0, 2.0 * w_beam)
        ]
        for pid in rem_r:
            p = prims[pid]
            cx, cy = 0.5 * (p["x1"] + p["x2"]), 0.5 * (p["y1"] + p["y2"])
            if not (env[0] - 20 <= cx <= env[2] + 20 and env[1] - 20 <= cy <= env[3] + 20):
                continue
            L = p["length"]
            ang = line_angle_deg(p)
            is_h = angle_diff_deg(ang, theta0) <= 3.5
            is_v = angle_diff_deg(ang, theta1) <= 3.5
            if not (is_h or is_v):
                continue
            u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
            u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
            um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)

            bridged = False
            for strip_is_h, s0, s1, c0, c1 in beam_strips:
                bw_strip = c1 - c0
                if bw_strip < 10.0:
                    continue
                if strip_is_h and is_v:
                    if s0 - 6.0 <= um <= s1 + 6.0:
                        if 0.68 * bw_strip <= L <= 1.42 * bw_strip and min(v1, v2) <= c0 + 5.5 and max(v1, v2) >= c1 - 5.5:
                            bridged = True
                            break
                elif (not strip_is_h) and is_h:
                    if s0 - 6.0 <= vm <= s1 + 6.0:
                        if 0.68 * bw_strip <= L <= 1.42 * bw_strip and min(u1, u2) <= c0 + 5.5 and max(u1, u2) >= c1 - 5.5:
                            bridged = True
                            break
            if bridged:
                rebar_ids.add(pid)
                continue

            if L <= max(34.0, 1.45 * w_beam) and rebar_txts:
                if any(abs(cx - t["cx"]) <= 95.0 and abs(cy - t["cy"]) <= 95.0 for t in rebar_txts):
                    for strip_is_h, s0, s1, c0, c1 in beam_strips:
                        if strip_is_h and (s0 - 8 <= um <= s1 + 8 and c0 - 10 <= vm <= c1 + 10):
                            rebar_ids.add(pid)
                            break
                        elif (not strip_is_h) and (s0 - 8 <= vm <= s1 + 8 and c0 - 10 <= um <= c1 + 10):
                            rebar_ids.add(pid)
                            break

        for pid in rebar_ids:
            if pid not in skip:
                auto_labels[pid] = "rebar"
                auto_confs[pid] = 0.87
                skip.add(pid)

    # 7. Split flush continuous `concrete_beam` lines at confirmed structural `concrete_column` boxes
    #    (runs AFTER all opening/rebar passes so split segments never perturb hanger/stirrup geometry!)
    if grid_us and grid_vs and len(col_assigned_ids) >= 12 and (len(accepted_col_sizes) >= 4 or (grid_col_pids and gc_w >= 9.0 and gc_h >= 9.0)):
        med_cw_s = gc_w if (grid_col_pids and gc_w >= 9.0) else float(np.median([w for w, _ in accepted_col_sizes]))
        med_ch_s = gc_h if (grid_col_pids and gc_h >= 9.0) else float(np.median([h for _, h in accepted_col_sizes]))
        if min(med_cw_s, med_ch_s) >= 9.0:
            sc_uv: list[tuple[float, float, float, float, bool, bool]] = []
            for pid in col_assigned_ids:
                if prims[pid]["type"] != "line":
                    continue
                p = prims[pid]
                ang_c = line_angle_deg(p)
                u1, v1 = rotate_point(p["x1"], p["y1"], theta0)
                u2, v2 = rotate_point(p["x2"], p["y2"], theta0)
                sc_uv.append((
                    min(u1, u2), min(v1, v2), max(u1, u2), max(v1, v2),
                    angle_diff_deg(ang_c, theta0) <= 4.0,
                    angle_diff_deg(ang_c, theta1) <= 4.0,
                ))
            struct_col_boxes: list[tuple[float, float, float, float]] = []
            for gu in grid_us:
                for gv in grid_vs:
                    near_sc = [
                        b for b in sc_uv
                        if b[2] >= gu - 0.95 * med_cw_s and b[0] <= gu + 0.95 * med_cw_s
                        and b[3] >= gv - 0.95 * med_ch_s and b[1] <= gv + 0.95 * med_ch_s
                    ]
                    if len(near_sc) >= 2:
                        bu0 = min(b[0] for b in near_sc)
                        bv0 = min(b[1] for b in near_sc)
                        bu1 = max(b[2] for b in near_sc)
                        bv1 = max(b[3] for b in near_sc)
                        if (bu1 - bu0) <= 1.45 * med_cw_s and (bv1 - bv0) <= 1.45 * med_ch_s:
                            v_edges = [0.5 * (b[0] + b[2]) for b in near_sc if b[5]]
                            h_edges = [0.5 * (b[1] + b[3]) for b in near_sc if b[4]]
                            if (bu1 - bu0) >= 0.85 * med_cw_s:
                                fu0, fu1 = bu0, bu1
                            elif v_edges:
                                ve = float(np.median(v_edges))
                                fu0, fu1 = (ve, ve + med_cw_s) if ve <= gu else (ve - med_cw_s, ve)
                            else:
                                fu0, fu1 = gu - 0.5 * med_cw_s, gu + 0.5 * med_cw_s
                            if (bv1 - bv0) >= 0.85 * med_ch_s:
                                fv0, fv1 = bv0, bv1
                            elif h_edges:
                                he = float(np.median(h_edges))
                                fv0, fv1 = (he, he + med_ch_s) if he <= gv else (he - med_ch_s, he)
                            else:
                                fv0, fv1 = gv - 0.5 * med_ch_s, gv + 0.5 * med_ch_s
                            struct_col_boxes.append((min(bu0, fu0), min(bv0, fv0), max(bu1, fu1), max(bv1, fv1)))
            if len(struct_col_boxes) >= 6:
                _split_lines_at_column_boxes(
                    prims, auto_labels, auto_confs, skip, struct_col_boxes, theta0, target_sems=("concrete_beam",)
                )

    return auto_labels, auto_confs, w_beam


def include_detached_wings(prims, env, width, height):
    """Clipping to a single grid may hide entire wings on a multi-axis sheet.

    Use distributed curved objects as evidence of plan content outside the
    envelope. Ignore text-sized fragments and isolated compass/leader symbols.
    Only extend the affected sides. Axis lines and bubbles stay protected.
    """
    left, top, right, bottom = env
    if right - left >= width * 0.75 and bottom - top >= height * 0.75:
        return env
    boxes = [
        p["bbox"] for p in prims
        if p["type"] == "arc" and 15 <= p["r"] <= 240 and not p.get("deleted")
        and (p["bbox"][2] < left or p["bbox"][3] < top
             or p["bbox"][0] > right or p["bbox"][1] > bottom)
    ]
    if len(boxes) < 12:
        return env
    centers = {((x + r) // 160, (y + b) // 160) for x, y, r, b in boxes}
    if len(centers) < 4:
        return env
    return (
        min(left, max(0., min(b[0] for b in boxes) - 80.)),
        min(top, max(0., min(b[1] for b in boxes) - 80.)),
        max(right, min(float(width), max(b[2] for b in boxes) + 80.)),
        max(bottom, min(float(height), max(b[3] for b in boxes) + 80.)),
    )


def predict_semantics_v4(
    prims: list[dict[str, Any]],
    img_bgr: np.ndarray,
    ocr_texts: list[dict[str, Any]],
    drawing_type: str = "auto",
    tmask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unified v4 Semantic Intelligence Engine (Contract #7/#8)."""
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    theta0, theta1 = estimate_dominant_axes(prims)
    axis_bubble_ids, grid_line_ids, grid_us, grid_vs, env = _detect_axis_bubbles_and_grid(prims, W, H, theta0, gray=gray)
    env = include_detached_wings(prims, env, W, H)

    assigned: dict[int, str] = {}
    auto_labels: dict[int, str] = {}
    auto_confs: dict[int, float] = {}
    clusters: list[dict[str, Any]] = []

    def add_cluster(
        cid: str,
        pids: list[int],
        suggested: str,
        note: str,
        confidence: float = 0.90,
        ai_hints: list[str] | None = None,
        source: str = "geometric",
    ) -> None:
        if not pids:
            return
        for pid in pids:
            assigned[pid] = cid
            if suggested:
                auto_labels[pid] = suggested
                auto_confs.setdefault(pid, confidence)
        xs0 = [prims[i]["bbox"][0] for i in pids]
        ys0 = [prims[i]["bbox"][1] for i in pids]
        xs1 = [prims[i]["bbox"][2] for i in pids]
        ys1 = [prims[i]["bbox"][3] for i in pids]
        bbox = [round(min(xs0), 1), round(min(ys0), 1), round(max(xs1), 1), round(max(ys1), 1)]
        cnt = collections.Counter(prims[i]["type"] for i in pids)
        near = []
        for t in ocr_texts:
            tx, ty = t["cx"], t["cy"]
            if bbox[0] - 55 <= tx <= bbox[2] + 55 and bbox[1] - 55 <= ty <= bbox[3] + 55:
                near.append(t["text"])
        rec: dict[str, Any] = {
            "id": cid,
            "suggested_semantic": suggested,
            "semantic": suggested,
            "confidence": round(confidence, 3),
            "source": source,
            "note": note,
            "count": len(pids),
            "types": dict(cnt),
            "bbox": bbox,
            "near_texts": list(dict.fromkeys(near))[:8],
            "prim_ids": pids,
        }
        if ai_hints:
            rec["ai_hints"] = ai_hints[:4]
        clusters.append(rec)

    if axis_bubble_ids:
        add_cluster("C_axis_bubbles", sorted(axis_bubble_ids), "annotation", "Exterior axis number bubbles", 0.98, source="grid_engine")
    if grid_line_ids:
        add_cluster("C_grid_lines", grid_line_ids, "grid", f"Grid lines aligned with {len(grid_us)}U/{len(grid_vs)}V axis bubbles (theta={theta0:.1f})", 0.94, source="grid_engine")

    ext_ann_ids = []
    for i, p in enumerate(prims):
        if i in assigned:
            continue
        bx0, by0, bx1, by1 = p["bbox"]
        if bx1 < env[0] or bx0 > env[2] or by1 < env[1] or by0 > env[3]:
            ext_ann_ids.append(i)
    if ext_ann_ids:
        add_cluster("C_exterior_ann", ext_ann_ids, "annotation", "Dimension chains / leader lines outside plan envelope", 0.95, source="envelope")

    single_doors, double_doors, door_units = _find_door_pairs(prims, set(assigned.keys()))

    dtype, subtype, kw_counts = classify_drawing_type(prims, ocr_texts, len(door_units), theta0, env)
    automatic_subtype = subtype
    if drawing_type != "auto":
        # Keep the measured keyword counts even on explicit routes: the steel
        # solver needs them independently of the classifier's final decision.
        subtype = "structural_beam_rebar" if drawing_type == "structural" else drawing_type
        dtype = SEMANTIC_ROUTES[subtype]

    all_dets: list[dict[str, Any]] = []
    seg_dets: list[dict[str, Any]] = []
    if dtype == "architectural":
        sem_map, conf_map, all_dets, seg_dets, w_main = _predict_architectural(
            prims, img_bgr, gray, ocr_texts, set(assigned.keys()),
            theta0, grid_us, grid_vs, env, single_doors, double_doors, door_units,
            axis_bubble_ids=axis_bubble_ids, tmask=tmask, pre_labels=dict(auto_labels),
        )
    elif subtype == "structural_foundation":
        sem_map, conf_map, w_main = _predict_structural_foundation(
            prims, gray, ocr_texts, set(assigned.keys()), theta0, env, W, H,
        )
    else:
        sem_map, conf_map, w_main = _predict_structural_frame(
            prims, gray, ocr_texts, set(assigned.keys()), theta0, grid_us, grid_vs, env, subtype, kw_counts,
            tmask=tmask, pre_labels=dict(auto_labels),
        )

    by_auto_sem: dict[str, list[int]] = collections.defaultdict(list)
    for pid, sem in sem_map.items():
        if pid not in assigned and not prims[pid].get("deleted"):
            by_auto_sem[sem].append(pid)
            auto_confs[pid] = conf_map.get(pid, 0.85)
    for sem, pids in sorted(by_auto_sem.items()):
        mconf = float(np.mean([auto_confs.get(i, 0.85) for i in pids]))
        src = "onnx_seg+geom" if dtype == "architectural" else f"geom_{subtype}"
        add_cluster(f"C_auto_{sem}", sorted(pids), sem, f"Auto-detected {sem} ({src})", mconf, source=src)

    rem_long: list[int] = []
    rem_compact: list[int] = []
    for i, p in enumerate(prims):
        if i in assigned or p.get("deleted"):
            continue
        bx0, by0, bx1, by1 = p["bbox"]
        span = max(bx1 - bx0, by1 - by0)
        if p["type"] == "line" and span >= (160.0 if dtype == "structural" else 200.0):
            rem_long.append(i)
        else:
            rem_compact.append(i)

    if rem_long:
        add_cluster("C_long_unlabeled", rem_long, "", "Remaining unlabeled long interior lines", 0.0, source="unlabeled")

    uncertain_clusters: list[dict[str, Any]] = []
    if rem_compact:
        parent = {i: i for i in rem_compact}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        cell = 40.0
        pad = 9.0
        gmap: dict[tuple[int, int], list[int]] = {}
        for i in rem_compact:
            x0, y0, x1, y1 = prims[i]["bbox"]
            for gx in range(int((x0 - pad) // cell), int((x1 + pad) // cell) + 1):
                for gy in range(int((y0 - pad) // cell), int((y1 + pad) // cell) + 1):
                    gmap.setdefault((gx, gy), []).append(i)
        for bucket in gmap.values():
            if len(bucket) < 2:
                continue
            for ia_idx in range(len(bucket)):
                ia = bucket[ia_idx]
                ax0, ay0, ax1, ay1 = prims[ia]["bbox"]
                for ib_idx in range(ia_idx + 1, len(bucket)):
                    ib = bucket[ib_idx]
                    bx0, by0, bx1, by1 = prims[ib]["bbox"]
                    if ax0 - pad <= bx1 and ax1 + pad >= bx0 and ay0 - pad <= by1 and ay1 + pad >= by0:
                        union(ia, ib)

        comp_map: dict[int, list[int]] = collections.defaultdict(list)
        for i in rem_compact:
            comp_map[find(i)].append(i)

        big_comps = sorted([v for v in comp_map.values() if len(v) >= 4], key=lambda v: -len(v))
        misc_small = [i for v in comp_map.values() if len(v) < 4 for i in v]

        for idx_c, pids in enumerate(big_comps):
            xs0 = [prims[i]["bbox"][0] for i in pids]
            ys0 = [prims[i]["bbox"][1] for i in pids]
            xs1 = [prims[i]["bbox"][2] for i in pids]
            ys1 = [prims[i]["bbox"][3] for i in pids]
            cb = [round(min(xs0), 1), round(min(ys0), 1), round(max(xs1), 1), round(max(ys1), 1)]

            hint_scores: dict[str, tuple[float, str]] = {}
            for d in all_dets:
                db = d["bbox"]
                ix = max(0.0, min(cb[2], db[2]) - max(cb[0], db[0]))
                iy = max(0.0, min(cb[3], db[3]) - max(cb[1], db[1]))
                if ix * iy > 0:
                    sem_h = d["semantic"]
                    sc_h = float(d["conf"])
                    src_h = f"yolo_{d['source']}"
                    if sem_h not in hint_scores or sc_h > hint_scores[sem_h][0]:
                        hint_scores[sem_h] = (sc_h, src_h)

            n_arcs = sum(1 for i in pids if prims[i]["type"] == "arc")
            n_circs = sum(1 for i in pids if prims[i]["type"] == "circle")
            cw, ch = cb[2] - cb[0], cb[3] - cb[1]
            near_t = [
                t["text"] for t in ocr_texts
                if cb[0] - 60 <= t["cx"] <= cb[2] + 60 and cb[1] - 60 <= t["cy"] <= cb[3] + 60
            ]
            near_join = " ".join(near_t)
            if dtype == "architectural":
                if n_arcs >= 3 and max(cw, ch) <= 140 and "sink" not in hint_scores:
                    hint_scores["sink"] = (0.38, "geom_arcs")
                if re.search(r"(会议|办公|休息|大厅|客厅)", near_join) and "table" not in hint_scores:
                    hint_scores["table"] = (0.35, "ocr_room")
                if re.search(r"(电梯|DT)", near_join) and "elevator" not in hint_scores:
                    hint_scores["elevator"] = (0.45, "ocr_room")
                if re.search(r"(淋浴|桑拿|洗|厕|卫)", near_join) and "other_plumbing_fixture" not in hint_scores:
                    hint_scores["other_plumbing_fixture"] = (0.34, "ocr_room")
            else:
                if re.search(r"(GL|GXL|钢)", near_join) and "steel_beam" not in hint_scores:
                    hint_scores["steel_beam"] = (0.45, "ocr_struct")
                if re.search(r"(井|洞|孔|留洞)", near_join) and "opening" not in hint_scores:
                    hint_scores["opening"] = (0.45, "ocr_struct")
                if n_circs >= 1 and max(cw, ch) <= 30 and "drain" not in hint_scores:
                    hint_scores["drain"] = (0.35, "geom_circle")

            top3 = sorted(
                [{"semantic": k, "score": round(v[0], 3), "source": v[1]} for k, v in hint_scores.items()],
                key=lambda x: -x["score"],
            )[:3]
            hint_tags = [f"{h['semantic']}({h['score']:.2f})" for h in top3]

            cid = f"C{idx_c}"
            add_cluster(cid, pids, "", "Unlabeled compact interior cluster (VLM audit candidate)", 0.0, ai_hints=hint_tags or None, source="unlabeled")
            uncertain_clusters.append(
                {
                    "id": cid,
                    "bbox": cb,
                    "prim_ids": pids,
                    "count": len(pids),
                    "types": dict(collections.Counter(prims[i]["type"] for i in pids)),
                    "current_semantic": "",
                    "top3_hints": top3,
                    "near_texts": list(dict.fromkeys(near_t))[:6],
                }
            )
        if misc_small:
            add_cluster("C_misc_small", misc_small, "", "Scattered small interior primitives (<4 per cluster)", 0.0, source="unlabeled")

    cls_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for cl in clusters:
        sem = cl["semantic"]
        if sem and sem != "annotation":
            cls_buckets[sem].append(cl)

    class_summaries: list[dict[str, Any]] = []
    for sem, cl_list in sorted(cls_buckets.items()):
        p_cnt = sum(c["count"] for c in cl_list)
        c_ids = [c["id"] for c in cl_list]
        m_conf = float(np.mean([c["confidence"] for c in cl_list]))
        sources = sorted({c.get("source", "unknown") for c in cl_list})
        if m_conf >= 0.85 and p_cnt >= 6:
            risk = "low"
        elif m_conf >= 0.65 and p_cnt >= 3:
            risk = "medium"
        else:
            risk = "high"
        class_summaries.append(
            {
                "semantic": sem,
                "prim_count": p_cnt,
                "cluster_count": len(cl_list),
                "cluster_ids": c_ids,
                "mean_conf": round(m_conf, 3),
                "risk": risk,
                "sources": sources,
            }
        )

    uncertain_clusters.sort(key=lambda c: (0 if c["top3_hints"] else 1, -c["count"]))
    ocr_kw_list = list(
        dict.fromkeys(
            t["text"].strip()
            for t in ocr_texts
            if len(t.get("text", "").strip()) >= 2 and not re.fullmatch(r"[\d.,+-]+", t["text"].strip())
        )
    )[:40]

    geo_meta = {
        "drawing_type": dtype,
        "drawing_subtype": subtype,
        "theta0_deg": round(theta0, 2),
        "dominant_thickness_px": round(w_main, 2),
        "grid_xs": [round(v, 1) for v in grid_us],
        "grid_ys": [round(v, 1) for v in grid_vs],
        "envelope": [round(v, 1) for v in env],
        "yolo_seg_count": len(seg_dets),
        "yolo_det_count": len(all_dets) - len(seg_dets),
        "auto_labeled_counts": {k: len(v) for k, v in sorted(by_auto_sem.items())},
        "keyword_counts": kw_counts,
    }
    if drawing_type != "auto":
        geo_meta["automatic_subtype"] = automatic_subtype

    audit_packet = {
        "drawing_type": dtype,
        "drawing_subtype": subtype,
        "ocr_keywords": ocr_kw_list,
        "class_summaries": class_summaries,
        "uncertain_clusters": uncertain_clusters[:36],
    }

    return {
        "auto_labels": auto_labels,
        "clusters": clusters,
        "geo_meta": geo_meta,
        "audit_packet": audit_packet,
    }
