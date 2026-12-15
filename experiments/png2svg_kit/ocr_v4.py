"""v4 Offline CAD OCR & Text Geometry Engine (PP-OCRv6 ONNX, CUDA->CPU auto).

Key upgrades over v3 ocr_tool.py:
- Fast 30ms OpenCV CC-height + orientation estimator chooses optimal tile scale & orientation
  resolution (e.g., 2.35x on dense tiny vertical rebar text, 1.85x on small text, 1.45x on
  standard plans) with zero-ringing INTER_LINEAR upscaling.
- Preserves rotated 4-point quads & true reading angles (handles arbitrary tilted CAD text such
  as +15/-10/-15/+45/+105 deg) with smart cls policy (no single-char 6<->9 / M<->W flips).
- Uses RapidOCR CTC single-character boxes (`return_single_char_box=True`) refined by zero-bleed
  central-band rotated ink projection to produce exact per-character (cx, cy, font_size, angle),
  handling mixed-size strings (e.g., CJK title + smaller scale ratio) and tightly stacked lines.
- Dedicated axis-bubble interior recognition with rim-free masking and per-char CTC boxes
  (extracts 1-4 char labels like 'A', '12', '2-R' cleanly without circle-rim distortion).
- Upright stacked vertical CJK recognition (e.g., vertical room labels at angle=0).
- Principled geometric FP rejection and precision per-character connected-component text masking.
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

_ENGINE_CACHE: dict[str, Any] = {}

_AXIS_LABEL_RE = re.compile(r"^[A-Za-z0-9]{1,3}(?:[/\-][A-Za-z0-9]{1,2})?$")
_REBAR_DIM_X_RE = re.compile(r"(?<=\d)\s*[×✕✖]\s*(?=\d)")
_SHORT_PUNC_CHARS = frozenset("-.,:;_'\"~*+=xacemnorsuvwz一二")
_WIDE_CHARS = frozenset("MW@#%&")
_NARROW_CHARS = frozenset("1IiJl|!.,:;()[]/'`\\")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_FULL_TO_HALF = str.maketrans({
    "：": ":",
    "（": "(",
    "）": ")",
    "；": ";",
    "，": ",",
    "－": "-",
    "–": "-",
    "—": "-",
    "／": "/",
    "＋": "+",
    "＝": "=",
    "＠": "@",
})
_REBAR_SYM_MAP = str.maketrans({
    "φ": "Φ",
    "Ø": "Φ",
    "ø": "Φ",
    "⌀": "Φ",
})


def _detect_cuda() -> bool:
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def get_ocr_engine(
    use_cuda: bool | None = None,
    score_thresh: float = 0.30,
    limit_side_len: int = 2240,
    box_thresh: float = 0.26,
    unclip_ratio: float = 1.45,
):
    cuda = _detect_cuda() if use_cuda is None else use_cuda
    key = f"v45|cuda={cuda}|th={score_thresh:.2f}|lim={limit_side_len}|bt={box_thresh:.2f}|uc={unclip_ratio:.2f}"
    if key in _ENGINE_CACHE:
        return _ENGINE_CACHE[key], cuda

    from rapidocr import RapidOCR

    params: dict[str, Any] = {
        "Global.text_score": score_thresh,
        "Global.return_word_box": True,
        "Global.return_single_char_box": True,
        "Global.use_cls": True,
        "Global.log_level": "warning",
        "Det.limit_side_len": limit_side_len,
        "Det.limit_type": "max",
        "Det.box_thresh": box_thresh,
        "Det.unclip_ratio": unclip_ratio,
        "Rec.rec_batch_num": 16,
        "Cls.cls_batch_num": 16,
    }
    if cuda:
        params["EngineConfig.onnxruntime.use_cuda"] = True
        params["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"] = 0

    try:
        engine = RapidOCR(params=params)
    except Exception:
        cuda = False
        params.pop("EngineConfig.onnxruntime.use_cuda", None)
        params.pop("EngineConfig.onnxruntime.cuda_ep_cfg.device_id", None)
        engine = RapidOCR(params=params)

    _ENGINE_CACHE[key] = engine
    return engine, cuda


def _is_cjk(ch: str) -> bool:
    return bool(_CJK_RE.match(ch))


def _char_width_weight(ch: str) -> float:
    if _is_cjk(ch):
        return 1.0
    if ch in _WIDE_CHARS:
        return 0.85
    if ch in _NARROW_CHARS:
        return 0.36
    return 0.62


def _normalize_cad_text(txt: str) -> str:
    """Apply general CAD punctuation & rebar symbol normalization."""
    s = txt.strip()
    if not s:
        return ""
    s = s.replace("%%131", "Φ").replace("%%132", "Φ").replace("%%130", "Φ").replace("%%c", "Φ").replace("%%C", "Φ")
    s = s.translate(_FULL_TO_HALF)
    s = s.translate(_REBAR_SYM_MAP)
    s = _REBAR_DIM_X_RE.sub("x", s)
    return s


def _snap_angle(deg: float, snap_tol: float = 2.8) -> float:
    """Normalize angle to (-180, 180] and snap near-cardinal CAD angles."""
    a = ((deg + 180.0) % 360.0) - 180.0
    if a <= -180.0:
        a += 360.0
    for target in (0.0, -90.0, 90.0, 180.0):
        diff = abs(((a - target + 180.0) % 360.0) - 180.0)
        if diff <= snap_tol:
            return target
    return round(a, 1)


def _quad_axes(pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Return (u_vec, L_u, v_vec, L_v) from ordered 4-point quad [TL, TR, BR, BL]."""
    u = 0.5 * ((pts[1] - pts[0]) + (pts[2] - pts[3]))
    v = 0.5 * ((pts[3] - pts[0]) + (pts[2] - pts[1]))
    lu = float(np.hypot(u[0], u[1]))
    lv = float(np.hypot(v[0], v[1]))
    return u, lu, v, lv


def _map_rot90_pts(pts: np.ndarray, orig_h: int) -> np.ndarray:
    """Map points from cv2.ROTATE_90_CLOCKWISE image back to original (x, y)."""
    out = np.empty_like(pts, dtype=float)
    out[:, 0] = pts[:, 1]
    out[:, 1] = (orig_h - 1) - pts[:, 0]
    return out


def _overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(aa, bb)


def _quad_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    """Fast containment-aware polygon overlap ratio between two 4-pt quads."""
    b1 = (float(q1[:, 0].min()), float(q1[:, 1].min()), float(q1[:, 0].max()), float(q1[:, 1].max()))
    b2 = (float(q2[:, 0].min()), float(q2[:, 1].min()), float(q2[:, 0].max()), float(q2[:, 1].max()))
    if b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1]:
        return 0.0
    try:
        p1 = q1.astype(np.float32)
        p2 = q2.astype(np.float32)
        a1 = abs(cv2.contourArea(p1))
        a2 = abs(cv2.contourArea(p2))
        if a1 < 1e-3 or a2 < 1e-3:
            return _overlap_ratio(b1, b2)
        inter_area, _ = cv2.intersectConvexConvex(p1, p2)
        return float(inter_area) / max(1e-6, min(a1, a2))
    except Exception:
        return _overlap_ratio(b1, b2)


def _quad_overlap_metrics(q1: np.ndarray, q2: np.ndarray) -> tuple[float, float]:
    """Return (containment_ratio = inter/min(a1,a2), true_iou = inter/(a1+a2-inter))."""
    b1 = (float(q1[:, 0].min()), float(q1[:, 1].min()), float(q1[:, 0].max()), float(q1[:, 1].max()))
    b2 = (float(q2[:, 0].min()), float(q2[:, 1].min()), float(q2[:, 0].max()), float(q2[:, 1].max()))
    if b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1]:
        return 0.0, 0.0
    try:
        p1 = q1.astype(np.float32)
        p2 = q2.astype(np.float32)
        a1 = abs(cv2.contourArea(p1))
        a2 = abs(cv2.contourArea(p2))
        if a1 < 1e-3 or a2 < 1e-3:
            r = _overlap_ratio(b1, b2)
            return r, r
        inter_area, _ = cv2.intersectConvexConvex(p1, p2)
        cont = float(inter_area) / max(1e-6, min(a1, a2))
        iou = float(inter_area) / max(1e-6, a1 + a2 - float(inter_area))
        return cont, iou
    except Exception:
        r = _overlap_ratio(b1, b2)
        return r, r


def _run_detailed_ocr(
    engine: Any,
    img_bgr: np.ndarray,
    allow_cls_flip: bool,
    score_thresh: float,
) -> list[dict[str, Any]]:
    """Run RapidOCR det + controlled cls + rec with CTC single-char boxes and rotated_180 flags."""
    from rapidocr.main import map_boxes_to_original, map_img_to_original

    ori_img = engine.load_img(img_bgr)
    ori_h, ori_w = ori_img.shape[:2]
    img, op_record = engine.preprocess_img(ori_img)

    try:
        cropped_img_list, det_res = engine.detect_and_crop(img, op_record)
    except Exception:
        return []
    if det_res.boxes is None or len(det_res.boxes) == 0 or not cropped_img_list:
        return []

    det_boxes_ori = map_boxes_to_original(det_res.boxes, op_record, ori_h, ori_w)
    ratio_h = op_record["preprocess"]["ratio_h"]
    ratio_w = op_record["preprocess"]["ratio_w"]
    cropped_ori = map_img_to_original(cropped_img_list, ratio_h, ratio_w)

    # Run recognition WITHOUT 180 flip first (fast & eliminates false 6<->9 / M<->W flips!)
    engine.return_word_box = True
    engine.return_single_char_box = True
    rec_res = engine.recognize_txt(cropped_img_list)
    if rec_res.txts is None:
        return []

    n = len(det_boxes_ori)
    txts = list(rec_res.txts)
    scores = [float(s) for s in rec_res.scores]
    word_infos = list(rec_res.word_results) if rec_res.word_results is not None else [None] * n
    rotated_180 = [False] * n

    # Optional controlled 180-deg check ONLY on rot90 pass for genuine +90/+105 deg multi-char runs
    if allow_cls_flip and cropped_img_list:
        check_idxs = [i for i in range(n) if scores[i] < 0.85]
        if check_idxs:
            try:
                sub_crops = [cropped_img_list[i] for i in check_idxs]
                cls_imgs, cls_res = engine.cls_and_rotate(sub_crops)
                cls_flags = engine.get_rotated_180_flags(cls_res) or [False] * len(check_idxs)
                flip_pairs = [
                    (check_idxs[k], cls_imgs[k])
                    for k, flg in enumerate(cls_flags)
                    if flg
                ]
                if flip_pairs:
                    rec_flip = engine.recognize_txt([c for _, c in flip_pairs])
                    if rec_flip.txts is not None:
                        for k, (idx, _) in enumerate(flip_pairs):
                            ftxt = str(rec_flip.txts[k]).strip()
                            fsc = float(rec_flip.scores[k])
                            fns_len = len(ftxt.replace(" ", ""))
                            if fns_len >= 2 and (
                                (fsc > scores[idx] + 0.06)
                                or (fsc >= 0.92 and scores[idx] < 0.86)
                            ):
                                txts[idx] = ftxt
                                scores[idx] = fsc
                                if rec_flip.word_results is not None:
                                    word_infos[idx] = rec_flip.word_results[k]
                                rotated_180[idx] = True
            except Exception:
                pass

    rec_res_merged = copy.copy(rec_res)
    rec_res_merged.txts = tuple(txts)
    rec_res_merged.scores = tuple(scores)
    rec_res_merged.word_results = tuple(word_infos)
    try:
        rec_with_boxes = engine.cal_rec_boxes(
            cropped_ori, det_boxes_ori, rec_res_merged, True, rotated_180
        )
        all_words = rec_with_boxes.word_results
    except Exception:
        all_words = None

    out: list[dict[str, Any]] = []
    for i in range(n):
        txt = str(txts[i]).strip()
        sc = float(scores[i])
        if not txt or sc < score_thresh:
            continue
        w_line = None
        if all_words is not None and i < len(all_words) and all_words[i]:
            w_line = [
                (str(wt), float(ws), np.asarray(wb, dtype=float))
                for wt, ws, wb in all_words[i]
                if wb is not None and str(wt).strip()
            ]
        out.append(
            {
                "text": txt,
                "score": sc,
                "pts": np.asarray(det_boxes_ori[i], dtype=float),
                "word_boxes": w_line,
                "rotated_180": rotated_180[i],
            }
        )
    return out


def _estimate_adaptive_scales_fast(
    bw_nolines: np.ndarray,
) -> tuple[tuple[float, int, int], tuple[float, int, int]]:
    """Estimate optimal (scale, tile, overlap) for 0-deg and rot90 in ~30ms via CC-height stats."""
    ncc, _, st, _ = cv2.connectedComponentsWithStats(bw_nolines, connectivity=8)
    if ncc <= 10:
        cfg = (1.45, 1344, 192)
        return cfg, cfg

    ws = st[1:, 2]
    hs = st[1:, 3]
    ar = st[1:, 4]
    mx = np.maximum(ws, hs)
    mn = np.minimum(ws, hs)
    ok = (ar >= 10) & (mx >= 5) & (mx <= 45) & (mn >= 3) & (mx / np.maximum(1, mn) <= 3.5)
    dims = mx[ok]
    if len(dims) < 40:
        cfg = (1.45, 1344, 192)
        return cfg, cfg

    p25 = float(np.percentile(dims, 25))
    med = float(np.median(dims))
    # Tiny glyphs (< 10px): infer whether predominantly vertical (w > h in original image!) or horizontal
    tiny_mask = ok & (mx <= 11)
    n_tiny = int(tiny_mask.sum())

    if med <= 8.5 and n_tiny >= 400:
        # Dense tiny structural rebar drawing (e.g. 7-10px glyphs)
        frac_vert = float((ws[tiny_mask] > hs[tiny_mask]).mean())
        hi_cfg = (2.75, 800, 160)
        std_cfg = (1.85, 1024, 160)
        if frac_vert >= 0.65:
            return std_cfg, hi_cfg
        if frac_vert <= 0.35:
            return hi_cfg, std_cfg
        return (2.50, 864, 160), (2.50, 864, 160)

    if med <= 9.5 or (p25 <= 8.5 and n_tiny >= 200):
        # Small CAD text (~10-12px)
        sm_cfg = (2.15, 1000, 160)
        return sm_cfg, sm_cfg

    if p25 <= 10.5 and len(dims) >= 700 and float(np.percentile(dims, 75)) >= 16.0:
        # Mixed architectural drawing with many ~12-14px door/window labels alongside larger labels
        mix_cfg = (1.85, 1024, 160)
        return mix_cfg, mix_cfg

    std_cfg = (1.50, 1152, 160)
    return std_cfg, std_cfg


def _tile_starts(length: int, tile_size: int, min_overlap: int) -> list[int]:
    """Compute minimal evenly-spaced tile start coordinates covering [0, length] with >= min_overlap."""
    if length <= tile_size:
        return [0]
    step_max = max(128, tile_size - min_overlap)
    n_tiles = math.ceil((length - tile_size) / step_max) + 1
    if n_tiles <= 1:
        return [0]
    return [int(round(i * (length - tile_size) / (n_tiles - 1))) for i in range(n_tiles)]


def _detect_axis_bubbles(
    engine: Any,
    gray: np.ndarray,
    bw: np.ndarray,
) -> tuple[list[dict[str, Any]], list[tuple[float, float, float]]]:
    """Detect hollow CAD axis circles and recognize their clean interior labels with CTC char boxes."""
    H, W = gray.shape
    contours, hier = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return [], []
    hier = hier[0]

    raw_circles: list[dict[str, Any]] = []
    seen: list[tuple[float, float]] = []
    for i, cnt in enumerate(contours):
        if hier[i][3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if not (20 <= w <= 130 and 20 <= h <= 130):
            continue
        if not (0.82 <= w / max(1, h) <= 1.22):
            continue
        area = cv2.contourArea(cnt)
        perim = cv2.arcLength(cnt, True)
        if perim < 1e-3:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.62:
            continue
        # Use minEnclosingCircle for accurate center/radius even when a 2-digit glyph grazes the rim!
        (mcx, mcy), mr = cv2.minEnclosingCircle(cnt)
        cx = float(mcx) if circ < 0.85 else (x + w / 2.0)
        cy = float(mcy) if circ < 0.85 else (y + h / 2.0)
        r = float(mr) if circ < 0.85 else (0.25 * (w + h))
        if circ < 0.78:
            angs = np.linspace(0, 2 * math.pi, 36, endpoint=False)
            r_hit = 0
            for a in angs:
                px = int(round(cx + (r + 0.8) * math.cos(a)))
                py = int(round(cy + (r + 0.8) * math.sin(a)))
                if 1 <= px < W - 1 and 1 <= py < H - 1:
                    if bw[py - 1 : py + 2, px - 1 : px + 2].any():
                        r_hit += 1
            if r_hit < 30:
                continue
        if any(math.hypot(cx - sx, cy - sy) < 0.7 * r for sx, sy in seen):
            continue
        seen.append((cx, cy))
        raw_circles.append({"cx": cx, "cy": cy, "r": r, "circ": circ})

    if not raw_circles:
        return [], []

    aligned_flags: list[bool] = []
    for i, ci in enumerate(raw_circles):
        has_partner = False
        same_r = []
        for j, cj in enumerate(raw_circles):
            if i == j:
                continue
            if abs(ci["r"] - cj["r"]) > max(3.5, 0.20 * max(ci["r"], cj["r"])):
                continue
            same_r.append(cj)
            if abs(ci["cx"] - cj["cx"]) <= 10.0 or abs(ci["cy"] - cj["cy"]) <= 10.0:
                has_partner = True
                break
        if not has_partner and len(same_r) >= 2:
            # Rotation-invariant collinear bubble row check (>=3 same-radius bubbles aligned along any angle!)
            x0c, y0c = ci["cx"], ci["cy"]
            for p_idx, c1 in enumerate(same_r):
                dx, dy = c1["cx"] - x0c, c1["cy"] - y0c
                L = math.hypot(dx, dy)
                if L < 2.0 * ci["r"]:
                    continue
                nx_b, ny_b = -dy / L, dx / L
                for q_idx in range(p_idx + 1, len(same_r)):
                    c2 = same_r[q_idx]
                    if abs((c2["cx"] - x0c) * nx_b + (c2["cy"] - y0c) * ny_b) <= 14.0:
                        has_partner = True
                        break
                if has_partner:
                    break
        aligned_flags.append(has_partner)

    cands: list[dict[str, Any]] = []
    crops: list[np.ndarray] = []
    all_bubble_rings: list[tuple[float, float, float]] = []

    for ci, is_aligned in zip(raw_circles, aligned_flags):
        if ci["circ"] < 0.78 and not is_aligned:
            continue
        cx, cy, r = ci["cx"], ci["cy"], ci["r"]
        x0, y0 = max(0, int(cx - r) - 1), max(0, int(cy - r) - 1)
        x1, y1 = min(W, int(cx + r) + 2), min(H, int(cy + r) + 2)
        patch_g = gray[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2

        # Rim-safe inner radius (r - 1.65) + rim-sliver CC removal keeps off-center interior letters
        # ('E','G','K','A') completely intact while eliminating thick-rim leakage on '2-A..2-U'!
        inner_r = max(4.0, r - 1.65)
        inner_mask = dist2 <= inner_r * inner_r
        inner_ink = (patch_g < 185) & inner_mask
        if int(inner_ink.sum()) < 8:
            inner_r = max(4.0, r - 1.25)
            inner_mask = dist2 <= inner_r * inner_r
            inner_ink = (patch_g < 185) & inner_mask

        n_ink = int(inner_ink.sum())
        disk_area = math.pi * inner_r * inner_r
        fill_ratio = n_ink / max(1.0, disk_area)
        if n_ink < 8 or fill_ratio > 0.55:
            continue

        # Remove tiny detached rim-arc slivers along the boundary of inner_mask
        ncc_i, lab_i, st_i, _ = cv2.connectedComponentsWithStats(inner_ink.astype(np.uint8), 8)
        if ncc_i > 2:
            rim_band = dist2 >= max(1.0, inner_r - 1.6) ** 2
            clean_ink = np.zeros_like(inner_ink)
            for cid in range(1, ncc_i):
                comp = lab_i == cid
                area_c = int(st_i[cid, 4])
                rim_frac = float((comp & rim_band).sum()) / max(1, area_c)
                if area_c <= 14 and rim_frac > 0.75:
                    continue
                clean_ink |= comp
            if int(clean_ink.sum()) >= 8:
                inner_ink = clean_ink

        ys, xs = np.nonzero(inner_ink)
        ix0, ix1 = int(xs.min()), int(xs.max()) + 1
        iy0, iy1 = int(ys.min()), int(ys.max()) + 1
        iw, ih = ix1 - ix0, iy1 - iy0

        if ih > 1.38 * r or iw > 1.85 * r:
            continue
        rim_ring = inner_ink & (dist2 >= max(1.0, inner_r - 2.0) ** 2)
        ry_pts, rx_pts = np.nonzero(rim_ring)
        if len(rx_pts) >= 4:
            angs = np.arctan2(y0 + ry_pts - cy, x0 + rx_pts - cx)
            a_sorted = np.sort(angs)
            gaps = np.diff(np.concatenate([a_sorted, [a_sorted[0] + 2 * math.pi]]))
            span = 2 * math.pi - float(gaps.max())
            if span > math.radians(150.0) and (ih > 1.18 * r or iw > 1.35 * r):
                continue

        clean = np.full_like(patch_g, 255)
        clean[inner_ink] = patch_g[inner_ink]
        sx0, sy0 = max(0, ix0 - 1), max(0, iy0 - 1)
        sx1, sy1 = min(clean.shape[1], ix1 + 1), min(clean.shape[0], iy1 + 1)
        sub = clean[sy0:sy1, sx0:sx1]
        pad = max(8, int(0.5 * max(ih, iw)))
        padded = cv2.copyMakeBorder(sub, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

        if is_aligned:
            all_bubble_rings.append((cx, cy, r))
        cands.append(
            {
                "cx": cx,
                "cy": cy,
                "r": r,
                "aligned": is_aligned,
                "tight": [x0 + ix0, y0 + iy0, x0 + ix1, y0 + iy1],
                "crop_origin": (x0 + sx0 - pad, y0 + sy0 - pad),
                "crop_wh": (padded.shape[1], padded.shape[0]),
                "ih": ih,
                "iw": iw,
            }
        )
        crops.append(bgr)

    if not crops:
        return [], all_bubble_rings

    if getattr(engine, "text_rec", None) is None or getattr(engine.text_rec, "session", None) is None:
        _ = engine(crops[0], use_det=False, use_cls=False, use_rec=True)

    engine.return_word_box = True
    engine.return_single_char_box = True
    try:
        rec_out = engine.recognize_txt(crops)
    except Exception:
        return [], all_bubble_rings

    if rec_out.txts is None:
        return [], all_bubble_rings

    # Compute CTC single-char boxes in bubble crop space -> map directly to original image coords!
    crop_boxes = np.array(
        [[[0, 0], [c["crop_wh"][0], 0], [c["crop_wh"][0], c["crop_wh"][1]], [0, c["crop_wh"][1]]] for c in cands],
        dtype=float,
    )
    all_words = None
    try:
        rec_wb = engine.cal_rec_boxes(crops, crop_boxes, copy.copy(rec_out), True, [False] * len(cands))
        all_words = rec_wb.word_results
    except Exception:
        all_words = None

    dets: list[dict[str, Any]] = []
    for idx, (c, txt, sc) in enumerate(zip(cands, rec_out.txts, rec_out.scores)):
        txt = _normalize_cad_text(str(txt).strip().replace(" ", ""))
        sc = float(sc)
        if not txt or not _AXIS_LABEL_RE.match(txt):
            continue
        min_sc = 0.65 if c["aligned"] else 0.90
        if sc < min_sc:
            continue
        if not c["aligned"] and txt in {"1", "I", "X", "J", "U", "n", "O", "0"}:
            continue
        if txt in {"1", "I"} and c["iw"] <= 3 and c["ih"] < 9:
            continue
        if any(ch.islower() for ch in txt) and sc < 0.90:
            continue

        tx0, ty0, tx1, ty1 = c["tight"]
        pts = np.array([[tx0, ty0], [tx1, ty0], [tx1, ty1], [tx0, ty1]], dtype=float)
        ox_off, oy_off = c["crop_origin"]
        wboxes = None
        if all_words is not None and idx < len(all_words) and all_words[idx]:
            wboxes = []
            for wt, ws, wb in all_words[idx]:
                if wb is None or not str(wt).strip():
                    continue
                wb_arr = np.asarray(wb, dtype=float)
                wb_arr[:, 0] += ox_off
                wb_arr[:, 1] += oy_off
                wboxes.append((str(wt), float(ws), wb_arr))

        dets.append(
            {
                "text": txt,
                "score": sc,
                "pts": pts,
                "angle": 0.0,
                "word_boxes": wboxes,
                "source": "axis_bubble",
                "bubble": (c["cx"], c["cy"], c["r"]),
            }
        )
    return dets, all_bubble_rings


def _check_upright_vertical_cjk(
    engine: Any,
    gray: np.ndarray,
    bw_nolines: np.ndarray,
    cand_pts: np.ndarray,
) -> tuple[list[dict[str, Any]], float]:
    """Test whether a tall narrow strip is upright stacked CJK chars (e.g., 服/务/台 at angle=0)."""
    H, W = gray.shape
    x0 = max(0, int(math.floor(cand_pts[:, 0].min())) - 2)
    y0 = max(0, int(math.floor(cand_pts[:, 1].min())) - 2)
    x1 = min(W, int(math.ceil(cand_pts[:, 0].max())) + 2)
    y1 = min(H, int(math.ceil(cand_pts[:, 1].max())) + 2)
    sw, sh = x1 - x0, y1 - y0
    if sw < 12 or sh < sw * 1.7 or sw > 90:
        return [], 0.0

    sub_bw = bw_nolines[y0:y1, x0:x1]
    if sub_bw.sum() < 20:
        return [], 0.0

    proj_y = sub_bw.sum(axis=1)
    active = proj_y > 0
    bands: list[tuple[int, int]] = []
    in_b = False
    b0 = 0
    for r in range(len(active)):
        if active[r] and not in_b:
            b0 = r
            in_b = True
        elif not active[r] and in_b:
            bands.append((b0, r))
            in_b = False
    if in_b:
        bands.append((b0, len(active)))

    merged: list[list[int]] = []
    for a, b in bands:
        if merged and (a - merged[-1][1]) <= max(2, int(sw * 0.14)):
            if (b - merged[-1][0]) <= sw * 1.35:
                merged[-1][1] = b
                continue
        merged.append([a, b])

    char_boxes: list[tuple[int, int, int, int]] = []
    crops: list[np.ndarray] = []
    for a, b in merged:
        bh = b - a
        if bh < sw * 0.45 or bh > sw * 1.6:
            continue
        cols = np.nonzero(sub_bw[a:b].sum(axis=0) > 0)[0]
        if len(cols) == 0:
            continue
        cx0, cx1 = x0 + int(cols[0]), x0 + int(cols[-1]) + 1
        cy0, cy1 = y0 + a, y0 + b
        cw = cx1 - cx0
        if cw < sw * 0.4:
            continue
        pad = max(6, int(0.35 * max(cw, bh)))
        patch = gray[cy0:cy1, cx0:cx1]
        padded = cv2.copyMakeBorder(patch, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        char_boxes.append((cx0, cy0, cx1, cy1))
        crops.append(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR))

    if len(crops) < 2:
        return [], 0.0

    try:
        rec_out = engine.recognize_txt(crops)
    except Exception:
        return [], 0.0
    if rec_out.txts is None:
        return [], 0.0

    results: list[dict[str, Any]] = []
    cjk_good = 0
    scores: list[float] = []
    for box, txt, sc in zip(char_boxes, rec_out.txts, rec_out.scores):
        txt = _normalize_cad_text(str(txt).strip())
        sc = float(sc)
        if len(txt) == 1 and _is_cjk(txt) and sc >= 0.80:
            cjk_good += 1
            scores.append(sc)
            bx0, by0, bx1, by1 = box
            pts = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=float)
            results.append(
                {
                    "text": txt,
                    "score": sc,
                    "pts": pts,
                    "angle": 0.0,
                    "word_boxes": None,
                    "source": "upright_stack",
                }
            )
    mean_sc = (sum(scores) / len(scores)) if scores else 0.0
    if cjk_good >= 2 and cjk_good >= len(crops) * 0.65 and mean_sc >= 0.88:
        return results, mean_sc
    return [], 0.0


def _isolate_central_ink_band(strip: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Strip full-width horizontal lines and isolate only the central text line band (protecting CJK radicals!)."""
    sh, sw = strip.shape
    cleaned = strip.copy()

    line_len = max(24, int(round(0.72 * sw)))
    if sw >= line_len and line_len >= 12:
        h_run = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)))
        if h_run.any():
            cleaned[h_run > 0] = 0

    proj_v = cleaned.sum(axis=1)
    peak = float(proj_v.max())
    if peak <= 0:
        return strip, 0, sh

    c0 = max(0, int(sh * 0.25))
    c1 = min(sh, max(c0 + 1, int(math.ceil(sh * 0.75))))
    anchor = c0 + int(np.argmax(proj_v[c0:c1]))
    if proj_v[anchor] == 0:
        anchor = int(np.argmax(proj_v))

    # Only break on 1px zero gaps OUTSIDE central 44% (or >=2 consecutive zero rows anywhere)
    # so horizontal top/bottom radical gaps inside Chinese glyphs (e.g. 室/三/意) never split them!
    mid_lo = int(sh * 0.28)
    mid_hi = int(math.ceil(sh * 0.72))

    v0 = anchor
    while v0 > 0:
        r_prev = v0 - 1
        if proj_v[r_prev] == 0:
            if r_prev <= mid_lo or (r_prev > 0 and proj_v[r_prev - 1] == 0):
                break
        if r_prev <= int(sh * 0.18) and proj_v[r_prev] <= 0.06 * peak and proj_v[r_prev] < proj_v[v0]:
            break
        v0 -= 1

    v1 = anchor + 1
    while v1 < sh:
        if proj_v[v1] == 0:
            if v1 >= mid_hi or (v1 + 1 < sh and proj_v[v1 + 1] == 0):
                break
        if v1 >= int(sh * 0.82) and proj_v[v1] <= 0.06 * peak and proj_v[v1] < proj_v[v1 - 1]:
            break
        v1 += 1

    out = np.zeros_like(cleaned)
    out[v0:v1, :] = cleaned[v0:v1, :]
    return out, v0, v1


def _refine_per_char_placement(
    text: str,
    orig_pts: np.ndarray,
    angle_deg: float,
    word_boxes: list[tuple[str, float, np.ndarray]] | None,
    bw_nolines: np.ndarray,
    bw: np.ndarray,
    source: str = "tile",
) -> tuple[list[dict[str, Any]], list[int], float]:
    """Compute exact per-character (cx, cy, font_size, angle) via CTC boxes + zero-bleed ink projection."""
    H, W = bw.shape
    rad = math.radians(angle_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -math.sin(rad), math.cos(rad)

    center = orig_pts.mean(axis=0)
    rel = orig_pts - center
    u_coords = rel[:, 0] * ux + rel[:, 1] * uy
    v_coords = rel[:, 0] * vx + rel[:, 1] * vy
    u_min, u_max = float(u_coords.min()), float(u_coords.max())
    v_min, v_max = float(v_coords.min()), float(v_coords.max())
    L_u = max(4.0, u_max - u_min)
    L_v = max(4.0, v_max - v_min)

    pad_u = 2.0
    pad_v = 1.0 if source in ("axis_bubble", "upright_stack") else 0.0
    strip_w = max(8, int(math.ceil(L_u + 2.0 * pad_u)))
    strip_h = max(6, int(math.ceil(L_v + 2.0 * pad_v)))

    u0_off = u_min - pad_u
    v0_off = v_min - pad_v

    def strip_to_orig(su: float, sv: float) -> tuple[float, float]:
        du = su + u0_off
        dv = sv + v0_off
        return float(center[0] + du * ux + dv * vx), float(center[1] + du * uy + dv * vy)

    def orig_to_strip(ox: float, oy: float) -> tuple[float, float]:
        dx, dy = ox - center[0], oy - center[1]
        return float(dx * ux + dy * uy - u0_off), float(dx * vx + dy * vy - v0_off)

    M = np.array(
        [
            [ux, uy, -(center[0] * ux + center[1] * uy) - u0_off],
            [vx, vy, -(center[0] * vx + center[1] * vy) - v0_off],
        ],
        dtype=np.float32,
    )
    strip_bw = cv2.warpAffine(bw, M, (strip_w, strip_h), flags=cv2.INTER_NEAREST, borderValue=0)

    if L_v >= 26.0 or source in ("axis_bubble", "upright_stack"):
        base_strip = strip_bw
    else:
        strip_nl = cv2.warpAffine(bw_nolines, M, (strip_w, strip_h), flags=cv2.INTER_NEAREST, borderValue=0)
        base_strip = strip_nl if int(strip_nl.sum()) >= max(4, int(0.30 * strip_bw.sum())) else strip_bw

    if source in ("axis_bubble", "upright_stack"):
        use_strip = base_strip
        band_v0, band_v1 = 0, strip_h
    else:
        use_strip, band_v0, band_v1 = _isolate_central_ink_band(base_strip)
        if int(use_strip.sum()) < 3:
            use_strip = base_strip
            band_v0, band_v1 = 0, strip_h

    ys_all, xs_all = np.nonzero(use_strip)
    if len(xs_all) >= 3:
        ink_u0, ink_u1 = float(xs_all.min()), float(xs_all.max())
        ink_v0, ink_v1 = float(ys_all.min()), float(ys_all.max())
    else:
        ink_u0, ink_u1 = pad_u, pad_u + L_u
        ink_v0, ink_v1 = float(band_v0), float(band_v1)

    band_h = max(4.0, (ink_v1 - ink_v0) + 1.0)
    band_vc = 0.5 * (ink_v0 + ink_v1)

    norm_text = _normalize_cad_text(text)
    chars_only = [c for c in norm_text if not c.isspace()]
    if not chars_only:
        return [], [0, 0, 0, 0], max(6.0, band_h * 1.18)

    init_spans: list[tuple[float, float]] | None = None
    if word_boxes:
        expanded_chars: list[str] = []
        expanded_spans: list[tuple[float, float]] = []
        for tok, _, wquad in word_boxes:
            tok_n = _normalize_cad_text(tok)
            tchars = [c for c in tok_n if not c.isspace()]
            if not tchars:
                continue
            w_u = [orig_to_strip(float(p[0]), float(p[1]))[0] for p in wquad]
            wu0, wu1 = max(0.0, min(w_u)), min(float(strip_w), max(w_u))
            if wu1 - wu0 < 1.0:
                wu0, wu1 = max(0.0, wu0 - 0.8), min(float(strip_w), wu1 + 0.8)
            if len(tchars) == 1:
                expanded_chars.append(tchars[0])
                expanded_spans.append((wu0, wu1))
            else:
                weights = [_char_width_weight(c) for c in tchars]
                wsum = sum(weights)
                cur = wu0
                for c, wt in zip(tchars, weights):
                    nxt = cur + (wu1 - wu0) * (wt / wsum)
                    expanded_chars.append(c)
                    expanded_spans.append((cur, nxt))
                    cur = nxt

        if len(expanded_chars) == len(chars_only):
            mids = [0.5 * (a + b) for a, b in expanded_spans]
            if all(mids[i] <= mids[i + 1] + 2.0 for i in range(len(mids) - 1)):
                # Compensate mild CTC column forward lead (~0.18 * avg_char_w, capped at 1.4px)
                # without rescaling to noisy ink extremes!
                widths_e = [max(1.0, b - a) for a, b in expanded_spans]
                lag = min(1.4, 0.18 * float(np.median(widths_e)))
                init_spans = [(max(0.0, a - lag), max(0.5, b - lag)) for a, b in expanded_spans]

    if init_spans is None:
        weights = [_char_width_weight(c) for c in chars_only]
        wsum = sum(weights)
        span_w = max(2.0, (ink_u1 - ink_u0) + 1.0)
        init_spans = []
        cur = ink_u0
        for wt in weights:
            nxt = cur + span_w * (wt / wsum)
            init_spans.append((cur, nxt))
            cur = nxt

    n_ch = len(chars_only)
    raw_uc: list[float] = []
    raw_vc: list[float | None] = []
    raw_h: list[float | None] = []
    char_boxes_strip: list[tuple[float, float, float, float]] = []

    for k, ch in enumerate(chars_only):
        su0, su1 = init_spans[k]
        left_lim = init_spans[k - 1][1] if k > 0 else max(0.0, ink_u0 - 1.0)
        right_lim = init_spans[k + 1][0] if k + 1 < n_ch else min(float(strip_w), ink_u1 + 1.0)
        lo = int(max(0, math.floor(min(su0, 0.5 * (su0 + left_lim)))))
        hi = int(min(strip_w, math.ceil(max(su1, 0.5 * (su1 + right_lim)))))
        if hi <= lo:
            lo = max(0, int(math.floor(su0)))
            hi = min(strip_w, max(lo + 1, int(math.ceil(su1))))

        c_lo = max(0, int(math.floor(su0)))
        c_hi = min(strip_w, max(c_lo + 1, int(math.ceil(su1))))
        slice_nl = use_strip[:, c_lo:c_hi]
        if int(slice_nl.sum()) < 2:
            slice_nl = use_strip[:, lo:hi]
            c_lo, c_hi = lo, hi

        ys_c, xs_c = np.nonzero(slice_nl)
        if len(xs_c) >= 2:
            cu0 = c_lo + float(xs_c.min())
            cu1 = c_lo + float(xs_c.max())
            cv0 = float(ys_c.min())
            cv1 = float(ys_c.max())
            ctc_mid = 0.5 * (su0 + su1)
            ink_mid = 0.5 * (cu0 + cu1)
            if abs(ink_mid - ctc_mid) <= max(2.2, 0.40 * (su1 - su0)):
                uc = ink_mid
            else:
                uc = 0.5 * (ink_mid + ctc_mid)
            ch_h = min(band_h, (cv1 - cv0) + 1.0)
            ch_vc = 0.5 * (cv0 + cv1)
            raw_uc.append(uc)
            raw_vc.append(ch_vc)
            raw_h.append(ch_h)
            char_boxes_strip.append((cu0, cv0, cu1 + 1.0, cv1 + 1.0))
        else:
            uc = 0.5 * (su0 + su1)
            raw_uc.append(uc)
            raw_vc.append(None)
            raw_h.append(None)
            char_boxes_strip.append((su0, ink_v0, su1, ink_v1))

    full_indices = [
        k for k, ch in enumerate(chars_only)
        if ch not in _SHORT_PUNC_CHARS and raw_h[k] is not None and raw_h[k] >= 3.5
    ]

    cjk_hs = [float(raw_h[k]) for k in full_indices if _is_cjk(chars_only[k])]  # type: ignore[arg-type]
    asc_hs = [float(raw_h[k]) for k in full_indices if not _is_cjk(chars_only[k])]  # type: ignore[arg-type]
    cjk_ref_h = float(np.percentile(cjk_hs, 70)) if cjk_hs else None
    asc_ref_h = float(np.percentile(asc_hs, 70)) if asc_hs else None
    cjk_ref_vc = float(np.median([float(raw_vc[k]) for k in full_indices if _is_cjk(chars_only[k])])) if cjk_hs else None  # type: ignore[arg-type]
    asc_ref_vc = float(np.median([float(raw_vc[k]) for k in full_indices if not _is_cjk(chars_only[k])])) if asc_hs else None  # type: ignore[arg-type]

    if cjk_ref_h is not None and asc_ref_h is not None:
        if max(cjk_ref_h, asc_ref_h) / max(1.0, min(cjk_ref_h, asc_ref_h)) <= 1.28:
            unif_h = float(np.percentile(cjk_hs + asc_hs, 70))
            unif_vc = float(np.median([float(raw_vc[k]) for k in full_indices]))  # type: ignore[arg-type]
            cjk_ref_h = asc_ref_h = unif_h
            cjk_ref_vc = asc_ref_vc = unif_vc

    final_h: list[float] = [0.0] * n_ch
    final_vc: list[float] = [0.0] * n_ch

    for k in full_indices:
        if _is_cjk(chars_only[k]) and cjk_ref_h is not None and cjk_ref_vc is not None:
            final_h[k], final_vc[k] = cjk_ref_h, cjk_ref_vc
        elif not _is_cjk(chars_only[k]) and asc_ref_h is not None and asc_ref_vc is not None:
            final_h[k], final_vc[k] = asc_ref_h, asc_ref_vc
        else:
            final_h[k] = float(raw_h[k])  # type: ignore[arg-type]
            final_vc[k] = float(raw_vc[k])  # type: ignore[arg-type]

    for k in range(n_ch):
        if k in full_indices:
            continue
        left_f = max((j for j in full_indices if j < k), default=None)
        right_f = min((j for j in full_indices if j > k), default=None)
        if left_f is not None and right_f is not None:
            if chars_only[k] in ":-/.,;" and not _is_cjk(chars_only[right_f]) and _is_cjk(chars_only[left_f]):
                final_h[k], final_vc[k] = final_h[right_f], final_vc[right_f]
            elif chars_only[k] in ":-/.,;" and not _is_cjk(chars_only[left_f]) and _is_cjk(chars_only[right_f]):
                final_h[k], final_vc[k] = final_h[left_f], final_vc[left_f]
            else:
                final_h[k] = 0.5 * (final_h[left_f] + final_h[right_f])
                final_vc[k] = 0.5 * (final_vc[left_f] + final_vc[right_f])
        elif left_f is not None:
            final_h[k], final_vc[k] = final_h[left_f], final_vc[left_f]
        elif right_f is not None:
            final_h[k], final_vc[k] = final_h[right_f], final_vc[right_f]
        else:
            final_h[k] = min(band_h, float(raw_h[k])) if raw_h[k] is not None else band_h
            final_vc[k] = float(raw_vc[k]) if raw_vc[k] is not None else band_vc

    chars_out: list[dict[str, Any]] = []
    all_x: list[float] = []
    all_y: list[float] = []
    for k, ch in enumerate(chars_only):
        ox, oy = strip_to_orig(raw_uc[k], final_vc[k])
        eff_h = max(4.5, min(final_h[k], band_h * 1.05))
        fs = round(max(6.0, eff_h * 1.18), 1)
        bu0, bv0, bu1, bv1 = char_boxes_strip[k]
        for px, py in (
            strip_to_orig(bu0, bv0),
            strip_to_orig(bu1, bv0),
            strip_to_orig(bu1, bv1),
            strip_to_orig(bu0, bv1),
        ):
            all_x.append(px)
            all_y.append(py)
        chars_out.append(
            {
                "ch": ch,
                "cx": round(ox, 1),
                "cy": round(oy, 1),
                "font_size": fs,
                "angle": round(angle_deg, 1),
            }
        )

    tx0 = max(0, int(math.floor(min(all_x)))) if all_x else max(0, int(orig_pts[:, 0].min()))
    ty0 = max(0, int(math.floor(min(all_y)))) if all_y else max(0, int(orig_pts[:, 1].min()))
    tx1 = min(W, int(math.ceil(max(all_x)))) if all_x else min(W, int(orig_pts[:, 0].max()))
    ty1 = min(H, int(math.ceil(max(all_y)))) if all_y else min(H, int(orig_pts[:, 1].max()))
    med_fs = round(float(np.median([c["font_size"] for c in chars_out])), 1)
    return chars_out, [tx0, ty0, max(tx0 + 1, tx1), max(ty0 + 1, ty1)], med_fs


def _is_geometric_false_positive(
    text: str,
    score: float,
    angle: float,
    tight: list[int],
    orig_pts: np.ndarray,
    bw: np.ndarray,
    long_hv: np.ndarray,
    source: str,
    bubble_rings: list[tuple[float, float, float]],
) -> bool:
    """General geometric filter rejecting CAD symbols/columns/fixtures hallucinated as text."""
    txt_ns = text.replace(" ", "")
    if not txt_ns:
        return True
    if source in ("axis_bubble", "upright_stack"):
        return False

    H, W = bw.shape
    tx0, ty0, tx1, ty1 = tight
    w, h = max(1, tx1 - tx0), max(1, ty1 - ty0)
    cx, cy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    _, lu, _, lv = _quad_axes(orig_pts)

    in_bubble = any(math.hypot(cx - bx, cy - by) <= br * 0.95 for bx, by, br in bubble_rings)
    is_tilted = (abs(angle) > 4.0) and (abs(abs(angle) - 90.0) > 4.0)

    # Giant boxes (>= 95px tall) with imperfect score are tables/fixtures, not CAD text
    if lv >= 95.0 and score < 0.90:
        return True
    # Giant non-CJK boxes (>= 72px tall) on CAD plans are fixture rows/beams, not text
    if lv >= 72.0 and not any(_is_cjk(c) for c in txt_ns):
        return True
    # Repeated oval/rectangular CAD fixture rows (squat toilets, sinks, columns) hallucinated as '000'/'OOO'
    if re.match(r"^[0Oo口日8]{2,}$", txt_ns) and lv >= 26.0 and score < 0.88:
        return True

    # 1) Single-character geometric noise filters
    if len(txt_ns) == 1:
        ch = txt_ns
        # Tiny punctuation dots (<= 5px) are never standalone text
        if not (ch.isalnum() or _is_cjk(ch)) and max(w, h) <= 6:
            return True
        if score < 0.58 and not ch.isalnum() and not _is_cjk(ch):
            return True
        if max(w, h) <= 9 and score < 0.88 and not in_bubble:
            return True
        # CRITICAL: A real upright 0-deg single ASCII alnum char (except M/W) NEVER has w > h * 1.18!
        # Catches BOTH horizontal oval fixtures (27x22 'Q'/'G') AND tiny sideways -90° chars (9x5 '2'/'3'/'C')!
        if abs(angle) < 15.0 and ch.isascii() and ch.isalnum() and ch not in "MWmw" and not in_bubble:
            if w > h * 1.18:
                return True
        # Round hollow geometric circles (w ~ h, >= 12px) read as standalone O/0/o/回/口 outside bubbles
        # Real CAD '0'/'O' is tall/narrow (h >= 1.3*w) and almost never standalone outside an axis bubble!
        if ch in "Oo0" and max(w, h) >= 12 and abs(w - h) <= 4 and not in_bubble:
            return True
        if ch in "Oo0回口e8Φ" and max(w, h) <= 18 and abs(w - h) <= 4 and score < 0.92 and not in_bubble:
            return True
        if ch in "0Oo" and max(w, h) >= 18 and not in_bubble:
            return True
        if ch in "DCO0U()|/-_十工T△」r#:" and score < 0.84 and not in_bubble:
            return True
        if is_tilted and score < 0.88 and not in_bubble:
            return True

        if not in_bubble:
            sub_bw = bw[ty0:ty1, tx0:tx1]
            tot = int(sub_bw.sum())
            if tot < 4:
                return True
            sub_nl = sub_bw & (1 - long_hv[ty0:ty1, tx0:tx1])
            res_ratio = float(sub_nl.sum()) / max(1, tot)
            if res_ratio < 0.42:
                return True

            pad = 24
            px0, py0 = max(0, tx0 - pad), max(0, ty0 - pad)
            px1, py1 = min(W, tx1 + pad), min(H, ty1 + pad)
            ncc, lab, st, _ = cv2.connectedComponentsWithStats(bw[py0:py1, px0:px1], 8)
            inner_lab = lab[ty0 - py0 : ty1 - py0, tx0 - px0 : tx1 - px0]
            iso_pix = 0
            for cid in np.unique(inner_lab):
                if cid == 0:
                    continue
                _, _, lw_c, lh_c, _ = st[cid]
                if lw_c <= w + 6 and lh_c <= h + 6:
                    iso_pix += int((inner_lab == cid).sum())
            iso_ratio = iso_pix / max(1, tot)

            if ch in "中由日口回申田工十大开王丰土干人用弗井一" and iso_ratio < 0.35:
                return True
            if iso_ratio < 0.20:
                if ch in "VMTIL17490OoQGgDCOUBJ" and (score < 0.93 or max(w, h) >= 22 or max(w, h) <= 10):
                    return True
                if score < 0.84:
                    return True

    # 2) Multi-character geometric noise filters
    if len(txt_ns) >= 2:
        if all(not (c.isalnum() or _is_cjk(c) or c == "Φ") for c in txt_ns) and score < 0.88:
            return True
        # Repeated 1-2 char non-digit fixture rows (e.g., 'OTOTO' urinals, '△△△', '00日', 'WW')
        if score < 0.78 and len(txt_ns) >= 3 and len(set(txt_ns)) <= 2 and not txt_ns.isdigit():
            return True
        if score < 0.70 and len(set(txt_ns)) <= 2 and not txt_ns.isdigit():
            return True
        if len(txt_ns) == 2 and lv <= 9.0 and score < 0.65:
            return True
        if is_tilted and len(txt_ns) <= 3 and score < 0.86:
            return True
        if score < 0.60 and lv >= 42.0 and not any(_is_cjk(c) for c in txt_ns):
            return True
        if len(txt_ns) <= 2 and all(c in "-=1I|0Oo.JW" for c in txt_ns) and score < 0.82:
            return True
        # Sideways 2-char horizontal read of tiny vertical digits (e.g. [1425..1433, 1640..1644] h=4px)
        if abs(angle) < 15.0 and len(txt_ns) <= 2 and h <= 5 and w >= h * 1.6 and not in_bubble:
            return True

    return False


def _make_line_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Create a 1px-thin straight-line morphological kernel at any angle (for rotation-invariant CAD line protection)."""
    rad = math.radians(angle_deg)
    dx = math.cos(rad) * (length - 1) * 0.5
    dy = math.sin(rad) * (length - 1) * 0.5
    kw = max(3, int(math.ceil(abs(dx) * 2.0)) + 1)
    kh = max(3, int(math.ceil(abs(dy) * 2.0)) + 1)
    if kw % 2 == 0:
        kw += 1
    if kh % 2 == 0:
        kh += 1
    cx, cy = kw // 2, kh // 2
    ker = np.zeros((kh, kw), dtype=np.uint8)
    p0 = (int(round(cx - dx)), int(round(cy - dy)))
    p1 = (int(round(cx + dx)), int(round(cy + dy)))
    cv2.line(ker, p0, p1, 1, thickness=1)
    return ker


def build_cc_text_mask_v4(
    gray: np.ndarray,
    ocr_items: list[dict[str, Any]],
    bubble_rings: list[tuple[float, float, float]] | None = None,
) -> np.ndarray:
    """Precision connected-component text mask protecting lines at ALL angles, arcs & bubble circles.

    Improvements over naive single-box CC masking:
    1. 12-orientation straight-line protection (0..165 deg every 15 deg) so rotated plans (e.g. 15/105 deg)
       and slanted structural/opening lines detach cleanly from touching text instead of forming a giant CC.
    2. Axis-bubble circle rim protection + clean interior erasure so bubble digits touching the rim never
       produce false-positive short lines/arcs while leaving the bubble circle 100% intact.
    3. Union-of-OCR-boxes CC containment so tightly stacked multi-line text blocks (e.g. stacked beam rebar
       annotations whose glyphs touch across rows) erase cleanly as a group.
    4. Tight per-character residual erasure (strictly excluding protected straight lines & bubble rims)
       for high-confidence glyphs grazing short geometric segments.
    """
    H, W = gray.shape
    bw = (gray < 180).astype(np.uint8)

    h_long = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (28, 1)))
    v_long = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 28)))
    k_d1 = np.eye(17, dtype=np.uint8)
    k_d2 = np.fliplr(k_d1)
    d1_long = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_d1)
    d2_long = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_d2)
    long_keep = cv2.dilate((h_long | v_long | d1_long | d2_long), np.ones((3, 3), np.uint8))

    # Protect verified axis-bubble circular rims from ever being erased (and detach interior digits touching the rim!)
    rim_mask: np.ndarray | None = None
    if bubble_rings:
        rim_mask = np.zeros((H, W), dtype=np.uint8)
        for bx, by, br in bubble_rings:
            cv2.circle(rim_mask, (int(round(bx)), int(round(by))), max(2, int(round(br))), 1, thickness=3)
        long_keep = np.maximum(long_keep, rim_mask)

    rem = (bw & (1 - long_keep)).astype(np.uint8)
    ncc, labels, stats, _ = cv2.connectedComponentsWithStats(rem, connectivity=8)

    erase_ids: set[int] = set()
    large_mask = np.zeros((H, W), dtype=np.uint8)
    # Build union-of-all-OCR-boxes ROI mask & tight high-conf char mask in one pass
    all_text_roi = np.zeros((H, W), dtype=np.uint8)
    tight_direct_mask = np.zeros((H, W), dtype=np.uint8)

    def _item_oriented_poly(d: dict[str, Any], pad_end_scale: float, pad_side_scale: float, pad_px: float) -> np.ndarray | None:
        chars = d.get("chars") or []
        if not chars:
            return None
        ang = float(d.get("angle", 0.0))
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        vx, vy = -math.sin(rad), math.cos(rad)
        pts_c = np.array([[float(c["cx"]), float(c["cy"])] for c in chars], dtype=float)
        max_fs = max(float(c.get("font_size", 14.0)) for c in chars)
        ctr = pts_c.mean(axis=0)
        rel = pts_c - ctr
        us = rel[:, 0] * ux + rel[:, 1] * uy
        vs = rel[:, 0] * vx + rel[:, 1] * vy
        u0 = float(us.min()) - pad_end_scale * max_fs - pad_px
        u1 = float(us.max()) + pad_end_scale * max_fs + pad_px
        v0 = float(vs.min()) - pad_side_scale * max_fs - pad_px
        v1 = float(vs.max()) + pad_side_scale * max_fs + pad_px
        return np.array(
            [
                [ctr[0] + u0 * ux + v0 * vx, ctr[1] + u0 * uy + v0 * vy],
                [ctr[0] + u1 * ux + v0 * vx, ctr[1] + u1 * uy + v0 * vy],
                [ctr[0] + u1 * ux + v1 * vx, ctr[1] + u1 * uy + v1 * vy],
                [ctr[0] + u0 * ux + v1 * vx, ctr[1] + u0 * uy + v1 * vy],
            ],
            dtype=np.float32,
        )

    for d in ocr_items:
        if d.get("deleted"):
            continue
        chars = d.get("chars")
        ang = float(d.get("angle", 0.0))
        sc_item = float(d.get("score", 1.0))
        is_horiz = abs(ang) < 5.0 or abs(abs(ang) - 180.0) < 5.0
        is_vert = abs(abs(ang) - 90.0) < 5.0

        if chars:
            char_boxes: list[tuple[int, int, int, int]] = []
            max_fs = 12.0
            for ch_item in chars:
                cx = float(ch_item["cx"])
                cy = float(ch_item["cy"])
                fs = float(ch_item.get("font_size", 16.0))
                if fs > max_fs:
                    max_fs = fs
                half = max(3.5, 0.56 * fs)
                bx0 = max(0, int(math.floor(cx - half)))
                by0 = max(0, int(math.floor(cy - half)))
                bx1 = min(W, int(math.ceil(cx + half)))
                by1 = min(H, int(math.ceil(cy + half)))
                bw_t = max(1, bx1 - bx0)
                bh_t = max(1, by1 - by0)
                char_boxes.append((bx0, by0, bx1, by1))
                all_text_roi[by0:by1, bx0:bx1] = 1
                if sc_item >= 0.68 and fs <= 22.0 and len(chars) >= 4:
                    thalf = max(2.6, 0.44 * fs)
                    tx0_c = max(0, int(math.floor(cx - thalf)))
                    ty0_c = max(0, int(math.floor(cy - thalf)))
                    tx1_c = min(W, int(math.ceil(cx + thalf)))
                    ty1_c = min(H, int(math.ceil(cy + thalf)))
                    tight_direct_mask[ty0_c:ty1_c, tx0_c:tx1_c] = 1

                if fs >= 38.0 and fs <= 105.0 and sc_item >= 0.85:
                    pad_l = int(fs * 0.8)
                    rx0, ry0 = max(0, bx0 - pad_l), max(0, by0 - pad_l)
                    rx1, ry1 = min(W, bx1 + pad_l), min(H, by1 + pad_l)
                    sub_b = bw[ry0:ry1, rx0:rx1]
                    klen = max(36, int(fs * 1.15))
                    lh = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
                    lv = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, klen)))
                    lk = cv2.dilate(lh | lv, np.ones((3, 3), np.uint8))
                    if rim_mask is not None:
                        lk = np.maximum(lk, rim_mask[ry0:ry1, rx0:rx1])
                    sub_rem = (sub_b & (1 - lk)).astype(np.uint8)
                    ln, llab, lstat, _ = cv2.connectedComponentsWithStats(sub_rem, connectivity=8)
                    ix0, iy0 = bx0 - rx0, by0 - ry0
                    ix1, iy1 = bx1 - rx0, by1 - ry0
                    for cid in np.unique(llab[iy0:iy1, ix0:ix1]):
                        if cid == 0:
                            continue
                        ccx, ccy, ccw, cch, _ = lstat[cid]
                        if (
                            ccx >= ix0 - 3
                            and ccy >= iy0 - 3
                            and (ccx + ccw) <= ix1 + 3
                            and (ccy + cch) <= iy1 + 3
                        ):
                            large_mask[ry0:ry1, rx0:rx1][llab == cid] = 255
                    continue

                for cid in np.unique(labels[by0:by1, bx0:bx1]):
                    if cid == 0 or cid in erase_ids:
                        continue
                    ccx, ccy, ccw, cch, _ = stats[cid]
                    if (
                        ccx >= bx0 - 2
                        and ccy >= by0 - 2
                        and (ccx + ccw) <= bx1 + 2
                        and (ccy + cch) <= by1 + 2
                        and ccw <= bw_t + 3
                        and cch <= bh_t + 3
                    ):
                        erase_ids.add(int(cid))

            # Pass 2: Catch touching multi-character glyph CCs (e.g. 'LL', '200', 'A8@200')
            # and boundary chars inside the detected quad along the reading axis!
            if len(chars) >= 1 and max_fs <= 90.0:
                tx0, ty0, tx1, ty1 = d["tight"]
                quad = d.get("quad")
                if quad and len(quad) == 4:
                    qxs = [float(p[0]) for p in quad]
                    qys = [float(p[1]) for p in quad]
                    qx0, qx1 = int(math.floor(min(qxs))), int(math.ceil(max(qxs)))
                    qy0, qy1 = int(math.floor(min(qys))), int(math.ceil(max(qys)))
                else:
                    qx0, qy0, qx1, qy1 = tx0, ty0, tx1, ty1

                max_cross = int(round(max_fs * 1.38)) + 4
                if is_horiz or is_vert:
                    if is_horiz:
                        ix0, ix1 = max(0, min(tx0, qx0) - 2), min(W, max(tx1, qx1) + 2)
                        iy0, iy1 = max(0, ty0 - 2), min(H, ty1 + 2)
                    else:
                        ix0, ix1 = max(0, tx0 - 2), min(W, tx1 + 2)
                        iy0, iy1 = max(0, min(ty0, qy0) - 2), min(H, max(ty1, qy1) + 2)
                    all_text_roi[iy0:iy1, ix0:ix1] = 1
                    if sc_item >= 0.72 and len(chars) >= 4 and max_fs <= 22.0:
                        tight_direct_mask[max(0, ty0) : min(H, ty1), max(0, tx0) : min(W, tx1)] = 1

                    for cid in np.unique(labels[iy0:iy1, ix0:ix1]):
                        if cid == 0 or cid in erase_ids:
                            continue
                        ccx, ccy, ccw, cch, _ = stats[cid]
                        if not (
                            ccx >= ix0 - 2
                            and ccy >= iy0 - 2
                            and (ccx + ccw) <= ix1 + 2
                            and (ccy + cch) <= iy1 + 2
                        ):
                            continue
                        if (is_horiz and cch > max_cross) or (is_vert and ccw > max_cross):
                            continue
                        erase_ids.add(int(cid))
                else:
                    poly = _item_oriented_poly(d, pad_end_scale=0.62, pad_side_scale=0.60, pad_px=2.0)
                    if poly is not None:
                        cv2.fillConvexPoly(all_text_roi, np.round(poly).astype(np.int32), 1)
                        if sc_item >= 0.72 and len(chars) >= 4 and max_fs <= 22.0:
                            tpoly = _item_oriented_poly(d, pad_end_scale=0.46, pad_side_scale=0.44, pad_px=0.5)
                            if tpoly is not None:
                                cv2.fillConvexPoly(tight_direct_mask, np.round(tpoly).astype(np.int32), 1)
                        px0 = max(0, int(math.floor(poly[:, 0].min())) - 1)
                        py0 = max(0, int(math.floor(poly[:, 1].min())) - 1)
                        px1 = min(W, int(math.ceil(poly[:, 0].max())) + 1)
                        py1 = min(H, int(math.ceil(poly[:, 1].max())) + 1)
                        if px1 > px0 and py1 > py0:
                            pmask = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
                            ploc = np.round(poly - np.array([px0, py0], dtype=np.float32)).astype(np.int32)
                            cv2.fillConvexPoly(pmask, ploc, 1)
                            sub_lab = labels[py0:py1, px0:px1]
                            for cid in np.unique(sub_lab[pmask > 0]):
                                if cid == 0 or cid in erase_ids:
                                    continue
                                ccx, ccy, ccw, cch, area_c = stats[cid]
                                if (
                                    ccx < px0 - 2
                                    or ccy < py0 - 2
                                    or (ccx + ccw) > px1 + 2
                                    or (ccy + cch) > py1 + 2
                                ):
                                    continue
                                in_cnt = int(((sub_lab == cid) & (pmask > 0)).sum())
                                if in_cnt >= 0.90 * area_c:
                                    erase_ids.add(int(cid))
        else:
            tx0, ty0, tx1, ty1 = d["tight"]
            bx0, by0 = max(0, tx0 - 1), max(0, ty0 - 1)
            bx1, by1 = min(W, tx1 + 1), min(H, ty1 + 1)
            bw_t = max(1, bx1 - bx0)
            bh_t = max(1, by1 - by0)
            all_text_roi[by0:by1, bx0:bx1] = 1
            for cid in np.unique(labels[by0:by1, bx0:bx1]):
                if cid == 0 or cid in erase_ids:
                    continue
                ccx, ccy, ccw, cch, _ = stats[cid]
                if (
                    ccx >= bx0 - 2
                    and ccy >= by0 - 2
                    and (ccx + ccw) <= bx1 + 2
                    and (ccy + cch) <= by1 + 2
                    and ccw <= bw_t + 4
                    and cch <= bh_t + 4
                ):
                    erase_ids.add(int(cid))

    # Pass 3: Union-of-OCR-boxes CC erasure (catches touching multi-line stacked text blocks cleanly!)
    if all_text_roi.any():
        roi_dil = cv2.dilate(all_text_roi, np.ones((3, 3), np.uint8)) > 0
        cand_cids = np.unique(labels[all_text_roi > 0])
        for cid_raw in cand_cids:
            cid = int(cid_raw)
            if cid == 0 or cid in erase_ids:
                continue
            ccx, ccy, ccw, cch, area_c = stats[cid]
            if max(ccw, cch) > 320 or area_c > 12000:
                continue
            sub_l = labels[ccy : ccy + cch, ccx : ccx + ccw] == cid
            in_cnt = int((sub_l & roi_dil[ccy : ccy + cch, ccx : ccx + ccw]).sum())
            if in_cnt >= 0.86 * area_c:
                erase_ids.add(cid)

    out = np.zeros((H, W), dtype=np.uint8)
    if erase_ids:
        lut = np.zeros(ncc, dtype=np.uint8)
        for cid in erase_ids:
            lut[cid] = 255
        out = lut[labels]
    if large_mask.any():
        out = np.maximum(out, large_mask)

    # Pass 4: Axis-bubble clean interior erasure (removes digits touching bubble rim without hurting rim!)
    if bubble_rings:
        active_centers = [
            (float(d["cx"]), float(d["cy"]))
            for d in ocr_items
            if not d.get("deleted")
        ]
        bub_inner = np.zeros((H, W), dtype=np.uint8)
        for bx, by, br in bubble_rings:
            if br < 6.0:
                continue
            if any(math.hypot(cx - bx, cy - by) <= br * 0.90 for cx, cy in active_centers):
                r_in = max(2, int(math.floor(br - 2.3)))
                cv2.circle(bub_inner, (int(round(bx)), int(round(by))), r_in, 1, thickness=-1)
        if bub_inner.any():
            out[(bub_inner > 0) & (rem > 0)] = 255

    # Pass 5: Tight per-char / tight-line direct erasure of residual `rem` pixels (strictly excludes `long_keep`!)
    if tight_direct_mask.any():
        out[(tight_direct_mask > 0) & (rem > 0)] = 255
    if rim_mask is not None:
        out[rim_mask > 0] = 0

    return out


def _make_review_montage(
    gray: np.ndarray,
    items: list[dict[str, Any]],
    out_path: Path,
    max_items: int = 36,
    score_cut: float = 0.88,
) -> list[dict[str, Any]]:
    """Create a numbered upright crop sheet for low-confidence detections."""
    low = [d for d in items if d["score"] < score_cut]
    if not low:
        return []
    low = sorted(low, key=lambda d: d["score"])[:max_items]
    H, W = gray.shape
    cols = 4
    cell_w, cell_h = 340, 112
    rows = math.ceil(len(low) / cols)
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)

    for idx, d in enumerate(low):
        r, c = divmod(idx, cols)
        ox, oy = c * cell_w, r * cell_h
        tx0, ty0, tx1, ty1 = d["tight"]
        pad = 14
        x0, y0 = max(0, tx0 - pad), max(0, ty0 - pad)
        x1, y1 = min(W, tx1 + pad), min(H, ty1 + pad)
        crop = gray[y0:y1, x0:x1]
        ang = float(d.get("angle", 0.0))
        if -135.0 <= ang <= -45.0:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        elif 45.0 <= ang <= 135.0:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        pil_c = Image.fromarray(crop).convert("RGB")
        mw, mh = cell_w - 12, cell_h - 32
        sc = min(mw / max(1, pil_c.width), mh / max(1, pil_c.height), 3.0)
        pil_c = pil_c.resize(
            (max(1, int(pil_c.width * sc)), max(1, int(pil_c.height * sc))),
            Image.Resampling.NEAREST,
        )
        draw.rectangle([ox + 1, oy + 1, ox + cell_w - 2, oy + cell_h - 2], outline=(180, 180, 180))
        hdr = f"{d['id']} ({d['score']:.2f}, {int(round(ang))}deg): {d['text']}"
        draw.text((ox + 6, oy + 4), hdr[:42], fill=(200, 30, 30))
        canvas.paste(pil_c, (ox + 6, oy + 26))

    canvas.save(out_path)
    return low


def run_cad_ocr_v4(
    cwd: Path,
    image_path: str = "input/drawing.png",
    tile_size: int | None = None,
    overlap: int | None = None,
    scale: float | None = None,
    score_threshold: float = 0.30,
    enable_axis_bubbles: bool = True,
) -> dict[str, Any]:
    """Run v4 multi-orientation adaptive CAD OCR with per-char ink placement and clean text mask."""
    t0 = time.time()
    cwd = Path(cwd)
    img_p = Path(image_path)
    if not img_p.is_absolute():
        img_p = (cwd / image_path).resolve()
    if not img_p.is_file():
        return {"ok": False, "error": f"Image not found: {image_path}"}

    img_bgr = cv2.imread(str(img_p))
    if img_bgr is None:
        return {"ok": False, "error": f"Failed to decode image: {image_path}"}
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bw = (gray < 180).astype(np.uint8)

    h36 = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (36, 1)))
    v36 = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 36)))
    long_hv = h36 | v36
    bw_nolines = (bw & (1 - long_hv)).astype(np.uint8)

    # Step 1: 30ms pure-CPU CC-height + dominant-orientation scale estimator
    if scale is None:
        cfg_h, cfg_v = _estimate_adaptive_scales_fast(bw_nolines)
    else:
        cfg_h = cfg_v = (float(scale), int(tile_size or 1280), int(overlap or 192))
    if tile_size is not None:
        cfg_h = (cfg_h[0], int(tile_size), cfg_h[2])
        cfg_v = (cfg_v[0], int(tile_size), cfg_v[2])
    if overlap is not None:
        cfg_h = (cfg_h[0], cfg_h[1], int(overlap))
        cfg_v = (cfg_v[0], cfg_v[1], int(overlap))

    # Tighter DBNet unclip_ratio on dense small/tiny text drawings prevents stacked lines from merging!
    max_sc = max(cfg_h[0], cfg_v[0])
    if max_sc >= 2.45:
        det_unclip, det_bt = 1.28, 0.22
    elif max_sc >= 2.05:
        det_unclip, det_bt = 1.33, 0.24
    else:
        det_unclip, det_bt = 1.45, 0.26
    engine, used_cuda = get_ocr_engine(score_thresh=score_threshold, box_thresh=det_bt, unclip_ratio=det_unclip)

    def _safe_detailed(patch: np.ndarray, allow_cls_flip: bool, th: float | None = None) -> list[dict[str, Any]]:
        nonlocal engine, used_cuda
        sc_th = score_threshold if th is None else th
        try:
            return _run_detailed_ocr(engine, patch, allow_cls_flip=allow_cls_flip, score_thresh=sc_th)
        except Exception:
            if used_cuda:
                engine, used_cuda = get_ocr_engine(
                    use_cuda=False, score_thresh=score_threshold, box_thresh=det_bt, unclip_ratio=det_unclip
                )
                return _run_detailed_ocr(engine, patch, allow_cls_flip=allow_cls_flip, score_thresh=sc_th)
            raise

    # Step 2: Axis bubble interior detection & recognition (~0.1s)
    dets: list[dict[str, Any]] = []
    bubble_rings: list[tuple[float, float, float]] = []
    if enable_axis_bubbles:
        bubble_dets, bubble_rings = _detect_axis_bubbles(engine, gray, bw)
        dets.extend(bubble_dets)

    vertical_stack_cands: list[tuple[np.ndarray, float]] = []

    def scan_tiles(src_img: np.ndarray, rotated: bool, src_tag: str, cfg: tuple[float, int, int]) -> None:
        sc_val, t_sz, ov = cfg
        sh, sw = src_img.shape[:2]
        ys = _tile_starts(sh, t_sz, ov)
        xs = _tile_starts(sw, t_sz, ov)
        for y0_ in ys:
            y1 = min(sh, y0_ + t_sz)
            for x0_ in xs:
                x1 = min(sw, x0_ + t_sz)
                patch = src_img[y0_:y1, x0_:x1]
                if int((patch[:, :, 0] < 200).sum()) < 15:
                    continue
                # INTER_LINEAR avoids cubic ringing halos on tiny <=10px 1px-stroke CAD glyphs (sc>=2.0);
                # INTER_CUBIC preserves sharper edges on normal/medium CAD text (sc<2.0).
                interp = cv2.INTER_LINEAR if sc_val >= 2.0 else cv2.INTER_CUBIC
                up = (
                    cv2.resize(patch, None, fx=sc_val, fy=sc_val, interpolation=interp)
                    if abs(sc_val - 1.0) > 1e-3
                    else patch
                )
                tile_dets = _safe_detailed(up, allow_cls_flip=rotated)
                for td in tile_dets:
                    txt = td["text"]
                    txt_ns = txt.replace(" ", "")
                    if not txt_ns:
                        continue
                    pts = td["pts"] / sc_val
                    pts[:, 0] += x0_
                    pts[:, 1] += y0_
                    bx0, by0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                    bx1, by1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                    if (bx1 - bx0) < 2.0 or (by1 - by0) < 2.0:
                        continue
                    margin = 3.5
                    if (
                        (x0_ > 0 and bx0 <= x0_ + margin)
                        or (x1 < sw and bx1 >= x1 - margin)
                        or (y0_ > 0 and by0 <= y0_ + margin)
                        or (y1 < sh and by1 >= y1 - margin)
                    ):
                        continue

                    u_vec, lu, v_vec, lv = _quad_axes(pts)
                    if lu < 1.5 or lv < 1.5:
                        continue

                    wboxes_mapped = None
                    if td["word_boxes"]:
                        wboxes_mapped = []
                        for wt, ws, wb in td["word_boxes"]:
                            wb2 = wb / sc_val
                            wb2[:, 0] += x0_
                            wb2[:, 1] += y0_
                            wboxes_mapped.append((wt, ws, wb2))

                    if rotated:
                        if len(txt_ns) < 2:
                            continue
                        min_ar = 0.92 if td["score"] >= 0.88 else 1.15
                        if lu < lv * min_ar:
                            continue
                        theta_tile = math.degrees(math.atan2(u_vec[1], u_vec[0]))
                        if abs(theta_tile) > 45.0:
                            continue
                        orig_pts = _map_rot90_pts(pts, H)
                        ocx, ocy = float(orig_pts[:, 0].mean()), float(orig_pts[:, 1].mean())
                        if any(math.hypot(ocx - bx, ocy - by) <= br * 1.05 for bx, by, br in bubble_rings):
                            continue
                        u_eff = -u_vec if td["rotated_180"] else u_vec
                        u_orig = np.array([u_eff[1], -u_eff[0]], dtype=float)
                        ang = _snap_angle(math.degrees(math.atan2(u_orig[1], u_orig[0])))
                        orig_wb = (
                            [(wt, ws, _map_rot90_pts(wb, H)) for wt, ws, wb in wboxes_mapped]
                            if wboxes_mapped
                            else None
                        )
                        if abs(abs(ang) - 90.0) <= 6.0 and sum(1 for c in txt_ns if _is_cjk(c)) >= 2:
                            vertical_stack_cands.append((orig_pts.copy(), td["score"]))
                        dets.append(
                            {
                                "text": txt,
                                "score": td["score"],
                                "pts": orig_pts,
                                "angle": ang,
                                "word_boxes": orig_wb,
                                "source": src_tag,
                            }
                        )
                    else:
                        if len(txt_ns) >= 2 and lv > lu * 1.55:
                            vertical_stack_cands.append((pts.copy(), 0.0))
                            continue
                        theta_tile = math.degrees(math.atan2(u_vec[1], u_vec[0]))
                        if abs(theta_tile) > 65.0:
                            continue
                        ang = _snap_angle(theta_tile)
                        pcx, pcy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                        in_bub = any(math.hypot(pcx - bx, pcy - by) <= br * 1.05 for bx, by, br in bubble_rings)
                        ambig_vert = (len(txt_ns) >= 2 and lv > lu * 1.10 and not in_bub)
                        dets.append(
                            {
                                "text": txt,
                                "score": td["score"],
                                "pts": pts,
                                "angle": ang,
                                "word_boxes": wboxes_mapped,
                                "source": "tile_ambig" if ambig_vert else src_tag,
                            }
                        )

    # Step 3: Primary 0-deg and rot90 tiled passes at per-orientation adaptive scales
    rot90_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    scan_tiles(img_bgr, rotated=False, src_tag="tile", cfg=cfg_h)
    scan_tiles(rot90_bgr, rotated=True, src_tag="tile", cfg=cfg_v)

    # Step 3b: P2-D Line-Suppressed High-Scale Boost for Dense Tiny CAD Text touching long straight lines!
    # Triggers ONLY on dense tiny structural rebar drawings (`scale >= 2.45`, e.g. 7-10px glyphs) and
    # enforces strict high confidence (`score >= 0.85`, `len >= 2`) so zero FP boxes mask real CAD lines!
    if max_sc >= 2.45:
        erase_hv = long_hv.copy()
        if H >= 3 and W >= 3:
            cross_v = (bw_nolines[:-2, :] > 0) & (bw_nolines[2:, :] > 0)
            cross_h = (bw_nolines[:, :-2] > 0) & (bw_nolines[:, 2:] > 0)
            erase_hv[1:-1, :][cross_v] = 0
            erase_hv[:, 1:-1][cross_h] = 0
        clean_bgr = img_bgr.copy()
        clean_bgr[erase_hv > 0] = 255
        if cfg_v[0] >= 2.45:
            rot90_clean = cv2.rotate(clean_bgr, cv2.ROTATE_90_CLOCKWISE)
            scan_tiles(rot90_clean, rotated=True, src_tag="tile_clean", cfg=(3.10, 700, 160))
        if cfg_h[0] >= 2.45:
            scan_tiles(clean_bgr, rotated=False, src_tag="tile_clean", cfg=(3.10, 700, 160))

    # Step 4: Full-image 0-deg macro pass (~0.15s) ONLY for genuine elongated large titles
    # (strict height [28..105px], aspect lu/lv >= 1.75, high score -> never grabs tables/urinals/stalls!)
    macro_scale = min(1.0, 1600.0 / max(W, H))
    macro_img = (
        cv2.resize(img_bgr, (int(round(W * macro_scale)), int(round(H * macro_scale))), interpolation=cv2.INTER_AREA)
        if macro_scale < 1.0
        else img_bgr
    )
    for td in _safe_detailed(macro_img, allow_cls_flip=False):
        txt = td["text"]
        txt_ns = txt.replace(" ", "")
        if len(txt_ns) < 3:
            continue
        pts = td["pts"] / macro_scale
        u_vec, lu, _, lv = _quad_axes(pts)
        theta = math.degrees(math.atan2(u_vec[1], u_vec[0]))
        has_cjk = any(_is_cjk(c) for c in txt_ns)
        min_sc = 0.86 if has_cjk else 0.88
        if (
            28.0 <= lv <= 105.0
            and lu >= lv * 1.25
            and abs(theta) <= 60.0
            and float(td["score"]) >= min_sc
        ):
            wboxes_m = (
                [(wt, ws, wb / macro_scale) for wt, ws, wb in td["word_boxes"]]
                if td["word_boxes"]
                else None
            )
            dets.append(
                {
                    "text": txt,
                    "score": td["score"],
                    "pts": pts,
                    "angle": _snap_angle(theta),
                    "word_boxes": wboxes_m,
                    "source": "macro",
                }
            )

    # Step 5: Upright stacked vertical CJK check (e.g., 服务台 at angle=0)
    if vertical_stack_cands:
        tested_centers: list[tuple[float, float]] = []
        for cpts, rot_sc in vertical_stack_cands:
            cc = cpts.mean(axis=0)
            if any(math.hypot(cc[0] - tc[0], cc[1] - tc[1]) < 20.0 for tc in tested_centers):
                continue
            tested_centers.append((float(cc[0]), float(cc[1])))
            up_dets, up_sc = _check_upright_vertical_cjk(engine, gray, bw_nolines, cpts)
            if up_dets and (rot_sc < 0.90 or up_sc >= rot_sc - 0.02):
                dets.extend(up_dets)

    # Step 6: Priority-aware NMS (multi-char strings ALWAYS beat lone single-char fragments!)
    for d in dets:
        d["norm_text"] = _normalize_cad_text(d["text"])
        d["ns_len"] = len(d["norm_text"].replace(" ", ""))
        pts = d["pts"]
        d["bbox"] = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
        _, lu, _, lv = _quad_axes(pts)
        d["lu"], d["lv"] = lu, lv

    def _sort_key(d: dict[str, Any]):
        src = d["source"]
        ns = d["ns_len"]
        sc = float(d["score"])
        if src in ("axis_bubble", "upright_stack"):
            tier = 5
        elif src == "macro" and d["lu"] >= 200.0 and d["lv"] >= 34.0 and sc >= 0.90:
            tier = 5
        elif src == "tile" and ns >= 2 and sc >= 0.60:
            tier = 4
        elif src == "tile_clean" and ns >= 2 and sc >= 0.72:
            tier = 3
        elif src == "tile":
            tier = 3
        elif src == "tile_clean" and sc >= 0.75:
            tier = 2
        elif src == "tile_ambig":
            tier = 2
        else:
            tier = 1
        conf_score = (sc ** 2.2) * (1.0 + 0.09 * min(ns, 14))
        return (tier, conf_score, d["lu"] * d["lv"])

    dets.sort(key=_sort_key, reverse=True)

    kept: list[dict[str, Any]] = []
    kept_quads: list[np.ndarray] = []
    kept_bboxes: list[tuple[float, float, float, float]] = []
    kept_meta: list[tuple[float, float, float, float]] = []  # (cx, cy, angle, lv)
    kept_bubbles: list[tuple[float, float, float]] = []

    for d in dets:
        if d["ns_len"] == 0:
            continue
        if d["source"] == "tile_clean" and (float(d["score"]) < 0.85 or d["ns_len"] < 2):
            continue
        bcx = 0.5 * (d["bbox"][0] + d["bbox"][2])
        bcy = 0.5 * (d["bbox"][1] + d["bbox"][3])
        if d["source"] != "axis_bubble":
            if any(math.hypot(bcx - bx, bcy - by) <= br * 0.92 for bx, by, br in kept_bubbles):
                continue

        overlapped = False
        db = d["bbox"]
        d_ang = float(d["angle"])
        d_lv = float(d["lv"])
        d_rad = math.radians(d_ang)
        d_nx, d_ny = -math.sin(d_rad), math.cos(d_rad)
        for kb, kq, (kcx, kcy, kang, klv) in zip(kept_bboxes, kept_quads, kept_meta):
            if db[2] <= kb[0] or kb[2] <= db[0] or db[3] <= kb[1] or kb[3] <= db[1]:
                continue
            cont, tiou = _quad_overlap_metrics(d["pts"], kq)
            if cont > 0.40:
                # Stacked parallel text line guard: two tightly stacked CAD text lines (e.g. beam callout
                # + rebar line 2px apart) can overlap >40% in unclipped DBNet boxes while their centerlines
                # are genuinely separated along the normal axis! Keep both unless true IoU > 0.42 or centers merge!
                da_ang = abs(((d_ang - kang + 180.0) % 360.0) - 180.0)
                if da_ang <= 15.0 and float(d["score"]) >= 0.62 and d["ns_len"] >= 2 and d_lv <= 22.0:
                    perp_sep = abs((bcx - kcx) * d_nx + (bcy - kcy) * d_ny)
                    if perp_sep >= 0.62 * min(d_lv, klv) and tiou < 0.40:
                        continue
                overlapped = True
                break
        if overlapped:
            continue

        chars_out, tight, med_fs = _refine_per_char_placement(
            d["norm_text"],
            d["pts"],
            d["angle"],
            d.get("word_boxes"),
            bw_nolines,
            bw,
            source=d["source"],
        )
        if not chars_out:
            continue

        if _is_geometric_false_positive(
            d["norm_text"],
            d["score"],
            d["angle"],
            tight,
            d["pts"],
            bw,
            long_hv,
            d["source"],
            bubble_rings,
        ):
            continue

        kept_quads.append(d["pts"])
        kept_bboxes.append(db)
        kept_meta.append((bcx, bcy, d_ang, d_lv))
        if d["source"] == "axis_bubble" and "bubble" in d:
            kept_bubbles.append(d["bubble"])

        tx0, ty0, tx1, ty1 = tight
        kept.append(
            {
                "id": f"T{len(kept)}",
                "text": d["norm_text"],
                "score": round(float(d["score"]), 3),
                "angle": round(float(d["angle"]), 1),
                "tight": [tx0, ty0, tx1, ty1],
                "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in d["pts"]],
                "font_size": med_fs,
                "cx": round((tx0 + tx1) / 2.0, 1),
                "cy": round((ty0 + ty1) / 2.0, 1),
                "chars": chars_out,
            }
        )

    work = cwd / "work"
    work.mkdir(parents=True, exist_ok=True)
    ocr_json_path = work / "ocr_texts.json"
    ocr_json_path.write_text(
        json.dumps(
            {
                "width": W,
                "height": H,
                "used_cuda": used_cuda,
                "ocr_version": "v4",
                "adaptive_scale": [cfg_h[0], cfg_v[0]],
                "texts": kept,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    tmask = build_cc_text_mask_v4(gray, kept, bubble_rings=bubble_rings)
    cv2.imwrite(str(work / "text_mask.png"), tmask)

    review_path = work / "ocr_review.png"
    review_low = _make_review_montage(gray, kept, review_path, max_items=36, score_cut=0.88)
    has_review = len(review_low) > 0

    elapsed = round(time.time() - t0, 2)
    horiz_n = sum(1 for t in kept if abs(t["angle"]) < 5.0)
    vert_n = sum(1 for t in kept if abs(abs(t["angle"]) - 90.0) < 5.0)
    tilted_n = len(kept) - horiz_n - vert_n

    return {
        "ok": True,
        "elapsed_sec": elapsed,
        "used_cuda": used_cuda,
        "adaptive_scale": f"{cfg_h[0]}/{cfg_v[0]}",
        "canvas": [W, H],
        "total_texts": len(kept),
        "total_chars": sum(len(t["chars"]) for t in kept),
        "horizontal_count": horiz_n,
        "vertical_count": vert_n,
        "tilted_count": tilted_n,
        "low_confidence_count": len([t for t in kept if t["score"] < 0.88]),
        "saved_json": "work/ocr_texts.json",
        "saved_mask": "work/text_mask.png",
        "review_image": "work/ocr_review.png" if has_review else None,
        "review_items": [t["id"] for t in review_low],
        "low_confidence_sample": [
            {"id": t["id"], "text": t["text"], "score": t["score"], "angle": t["angle"], "tight": t["tight"]}
            for t in review_low
        ],
        "texts_preview": [
            {"id": t["id"], "text": t["text"], "score": t["score"], "angle": t["angle"], "cx": t["cx"], "cy": t["cy"]}
            for t in kept[:30]
        ],
    }


# Convenience aliases for drop-in compatibility
run_cad_ocr = run_cad_ocr_v4
build_cc_text_mask = build_cc_text_mask_v4
