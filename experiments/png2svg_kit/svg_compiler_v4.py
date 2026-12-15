"""v4 Competition SVG Compiler, Deterministic Verifier, and Visual Contact-Sheet Renderer.

Features:
- Strict UTF-8 competition SVG emission supporting per-character OCR placement (`chars`),
  arbitrary-angle text fallback, zero degenerate primitives, and zero format warnings.
- Deterministic local verification (strict XML/spec checks + CairoSVG 4px bidirectional
  rendered geometry P/R/F1 + semantic summary + Top-4 residual hotspots).
- High-clarity visual renderers for parallel VLM auditing:
  - Downscaled original drawing with coordinate rulers
  - Color-coded semantic map over faint original ink + legend bar
  - Side-by-side Context + Highlighted-Cluster Contact Sheets (6 cells/sheet)
"""

from __future__ import annotations

import collections
import html
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cairosvg
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

TARGET_SEMANTICS: set[str] = {
    "grid",
    "single_leaf_door",
    "double_leaf_door",
    "unequal_leaf_double_door",
    "other_door",
    "elevator",
    "stairs",
    "sink",
    "urinal",
    "toilet",
    "bathtub",
    "squat_toilet",
    "other_plumbing_fixture",
    "drain",
    "table",
    "chair",
    "bed",
    "sofa",
    "opening",
    "glass",
    "wall",
    "concrete_column",
    "steel_column",
    "concrete_beam",
    "steel_beam",
    "parking_space",
    "foundation",
    "pile",
    "rebar",
    "fire_hydrant",
}

VALID_SEMANTICS: set[str] = TARGET_SEMANTICS | {"annotation"}

SEM_COLORS: dict[str, tuple[int, int, int]] = {
    "grid": (130, 130, 130),
    "annotation": (175, 145, 205),
    "wall": (139, 69, 19),
    "glass": (0, 145, 255),
    "single_leaf_door": (220, 40, 40),
    "double_leaf_door": (255, 95, 25),
    "unequal_leaf_double_door": (235, 55, 115),
    "other_door": (185, 25, 85),
    "stairs": (225, 165, 0),
    "elevator": (20, 155, 75),
    "sink": (0, 185, 160),
    "urinal": (0, 145, 205),
    "toilet": (40, 200, 120),
    "bathtub": (235, 70, 155),
    "squat_toilet": (15, 130, 130),
    "other_plumbing_fixture": (90, 160, 150),
    "drain": (65, 105, 225),
    "table": (180, 110, 60),
    "chair": (200, 140, 80),
    "bed": (170, 80, 150),
    "sofa": (210, 95, 175),
    "opening": (220, 20, 60),
    "concrete_column": (165, 45, 35),
    "steel_column": (145, 30, 235),
    "concrete_beam": (34, 145, 34),
    "steel_beam": (120, 85, 215),
    "parking_space": (95, 190, 85),
    "foundation": (240, 135, 0),
    "pile": (205, 105, 0),
    "rebar": (35, 85, 175),
    "fire_hydrant": (255, 35, 125),
    "": (205, 205, 205),
}

PALETTE: list[tuple[int, int, int]] = [
    (220, 40, 40),
    (30, 120, 230),
    (20, 160, 70),
    (210, 120, 10),
    (150, 40, 200),
    (0, 165, 175),
    (200, 30, 130),
    (110, 150, 20),
    (160, 80, 40),
    (60, 70, 210),
]

_FONT_CACHE: dict[int, Any] = {}


def _get_pil_font(size: int = 13):
    """Load a crisp CJK-capable font for contact sheet headers so Chinese OCR text renders legibly."""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font = None
    for path in candidates:
        if Path(path).is_file():
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _is_finite(*vals: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def _prim_bbox(p: dict[str, Any]) -> list[float]:
    t = p["type"]
    if t == "line":
        return [
            round(min(p["x1"], p["x2"]), 1),
            round(min(p["y1"], p["y2"]), 1),
            round(max(p["x1"], p["x2"]), 1),
            round(max(p["y1"], p["y2"]), 1),
        ]
    if t == "circle":
        cx, cy, r = p["cx"], p["cy"], p["r"]
        return [round(cx - r, 1), round(cy - r, 1), round(cx + r, 1), round(cy + r, 1)]
    if t == "arc":
        if "a0" in p and "a1" in p and "cx" in p and "cy" in p and "r" in p:
            angs = np.linspace(float(p["a0"]), float(p["a1"]), 17)
            xs = float(p["cx"]) + float(p["r"]) * np.cos(angs)
            ys = float(p["cy"]) + float(p["r"]) * np.sin(angs)
            return [round(float(xs.min()), 1), round(float(ys.min()), 1), round(float(xs.max()), 1), round(float(ys.max()), 1)]
        return [
            round(min(p["sx"], p["ex"]), 1),
            round(min(p["sy"], p["ey"]), 1),
            round(max(p["sx"], p["ex"]), 1),
            round(max(p["sy"], p["ey"]), 1),
        ]
    return [0.0, 0.0, 0.0, 0.0]


def draw_prim(
    img: np.ndarray,
    p: dict[str, Any],
    ox: float,
    oy: float,
    scale: float,
    color_bgr: tuple[int, int, int],
    thick: int = 2,
) -> None:
    t = p["type"]
    if t == "line":
        p1 = (int(round((p["x1"] - ox) * scale)), int(round((p["y1"] - oy) * scale)))
        p2 = (int(round((p["x2"] - ox) * scale)), int(round((p["y2"] - oy) * scale)))
        cv2.line(img, p1, p2, color_bgr, thick, cv2.LINE_AA)
    elif t == "circle":
        c = (int(round((p["cx"] - ox) * scale)), int(round((p["cy"] - oy) * scale)))
        r = max(1, int(round(p["r"] * scale)))
        cv2.circle(img, c, r, color_bgr, thick, cv2.LINE_AA)
    elif t == "arc":
        if "a0" in p and "a1" in p and "cx" in p and "cy" in p and "r" in p:
            span = abs(float(p.get("span_deg", math.degrees(abs(p["a1"] - p["a0"])))))
            angs = np.linspace(float(p["a0"]), float(p["a1"]), max(8, int(span / 6.0) + 2))
            xs = ((float(p["cx"]) + float(p["r"]) * np.cos(angs) - ox) * scale).round().astype(np.int32)
            ys = ((float(p["cy"]) + float(p["r"]) * np.sin(angs) - oy) * scale).round().astype(np.int32)
            pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, color_bgr, thick, cv2.LINE_AA)
        else:
            p1 = (int(round((p["sx"] - ox) * scale)), int(round((p["sy"] - oy) * scale)))
            p2 = (int(round((p["ex"] - ox) * scale)), int(round((p["ey"] - oy) * scale)))
            cv2.line(img, p1, p2, color_bgr, thick, cv2.LINE_AA)


def _draw_ruler_grid(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, scale: float) -> None:
    out_h, out_w = img.shape[:2]
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    step = 200 if max(cw, ch) <= 1800 else 500
    for gx in range((x0 // step + 1) * step, x1, step):
        px = int(round((gx - x0) * scale))
        if 0 <= px < out_w:
            cv2.line(img, (px, 0), (px, out_h), (232, 236, 246), 1)
            cv2.putText(img, str(gx), (px + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 155), 1, cv2.LINE_AA)
    for gy in range((y0 // step + 1) * step, y1, step):
        py = int(round((gy - y0) * scale))
        if 0 <= py < out_h:
            cv2.line(img, (0, py), (out_w, py), (232, 236, 246), 1)
            cv2.putText(img, str(gy), (3, max(12, py - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 155), 1, cv2.LINE_AA)


def render_original_with_grid(gray: np.ndarray, out_path: Path, max_w: int = 1600, max_h: int = 1050) -> Path:
    """Render a crisp downscaled original drawing with coordinate rulers for VLM overview."""
    H, W = gray.shape
    scale = min(max_w / max(1, W), max_h / max(1, H), 1.0)
    mw, mh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    # Preserve thin CAD dark strokes via morphological min-pooling before INTER_AREA when downscaling heavily
    if scale < 0.65:
        k = max(2, int(round(1.0 / scale * 0.6)))
        thickened = cv2.erode(gray, np.ones((k, k), np.uint8))
        small = cv2.resize(thickened, (mw, mh), interpolation=cv2.INTER_AREA)
    else:
        small = cv2.resize(gray, (mw, mh), interpolation=cv2.INTER_AREA)
    vis = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    _draw_ruler_grid(vis, 0, 0, W, H, scale)
    cv2.imwrite(str(out_path), vis)
    return out_path


def render_semantic_overview(
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    out_path: Path,
    max_w: int = 1600,
    max_h: int = 1000,
) -> dict[str, int]:
    """Render color-coded semantic map over faint original ink + crisp legend bar."""
    H, W = gray.shape
    scale = min(max_w / max(1, W), max_h / max(1, H), 1.0)
    mw, mh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))

    # Faint original drawing underneath so VLM sees BOTH labeled primitives AND raw context/text!
    if scale < 0.65:
        thick_g = cv2.erode(gray, np.ones((2, 2), np.uint8))
        small_g = cv2.resize(thick_g, (mw, mh), interpolation=cv2.INTER_AREA)
    else:
        small_g = cv2.resize(gray, (mw, mh), interpolation=cv2.INTER_AREA)
    faint = np.clip(small_g.astype(np.float32) * 0.30 + 178.0, 0, 255).astype(np.uint8)
    canvas = cv2.cvtColor(faint, cv2.COLOR_GRAY2BGR)
    _draw_ruler_grid(canvas, 0, 0, W, H, scale)

    sem_counts: collections.Counter[str] = collections.Counter()
    # Draw unlabeled / annotation first, then target semantics on top so important classes pop!
    ordered = []
    for p in prims:
        if p.get("deleted"):
            continue
        s = (p.get("semantic") or "").strip()
        sem_counts[s or "<unlabeled>"] += 1
        prio = 0 if not s else (1 if s == "annotation" else (2 if s in ("grid", "wall") else 3))
        ordered.append((prio, s, p))
    ordered.sort(key=lambda x: x[0])

    for prio, s, p in ordered:
        rgb = SEM_COLORS.get(s, (180, 180, 180))
        bgr = (rgb[2], rgb[1], rgb[0])
        thick = 1 if prio <= 1 else 2
        draw_prim(canvas, p, 0.0, 0.0, scale, bgr, thick=thick)

    # Legend bar at bottom
    active_sems = sorted(k for k in sem_counts if k != "<unlabeled>")
    if "<unlabeled>" in sem_counts:
        active_sems.append("<unlabeled>")

    # Measure required rows
    rows_needed = 1
    lx = 10
    for sname in active_sems:
        lbl = f"{sname}({sem_counts[sname]})"
        (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        if lx + tw + 28 > mw:
            rows_needed += 1
            lx = 10
        lx += tw + 28

    leg_h = max(38, rows_needed * 24 + 14)
    panel = np.full((mh + leg_h, mw, 3), 248, dtype=np.uint8)
    panel[:mh, :mw] = canvas
    cv2.line(panel, (0, mh), (mw, mh), (190, 190, 190), 1)

    lx, ly = 10, mh + 20
    for sname in active_sems:
        rgb = SEM_COLORS.get("" if sname == "<unlabeled>" else sname, (150, 150, 150))
        bgr = (rgb[2], rgb[1], rgb[0])
        lbl = f"{sname}({sem_counts[sname]})"
        (tw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        if lx + tw + 28 > mw:
            lx = 10
            ly += 24
        cv2.rectangle(panel, (lx, ly - 11), (lx + 13, ly + 2), bgr, -1)
        cv2.rectangle(panel, (lx, ly - 11), (lx + 13, ly + 2), (80, 80, 80), 1)
        cv2.putText(panel, lbl, (lx + 17, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (25, 25, 25), 1, cv2.LINE_AA)
        lx += tw + 28

    cv2.imwrite(str(out_path), panel)
    return dict(sem_counts)


def render_cluster_contact_sheets(
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    selected_clusters: list[dict[str, Any]],
    out_dir: Path,
    cells_per_sheet: int = 6,
    cols: int = 2,
) -> list[dict[str, Any]]:
    """Build crisp side-by-side (Context | Highlighted Cluster) contact sheets for parallel VLM audit.

    Each cell shows:
    - Top header bar (CJK-capable font): ID, primitive count/types, current label, AI hints, nearby OCR text.
    - Left sub-panel: wide raw drawing context with green box around the cluster (shows room & labels).
    - Right sub-panel: tight zoomed crop with faint raw ink + cluster primitives highlighted in vivid red/magenta.
    """
    H, W = gray.shape
    out_dir.mkdir(parents=True, exist_ok=True)
    if not selected_clusters:
        return []

    prim_by_id = {p["id"]: p for p in prims}
    sheets: list[dict[str, Any]] = []
    cell_w = 680
    hdr_h = 38
    sub_h = 250
    cell_h = hdr_h + sub_h + 6
    sub_w = (cell_w - 18) // 2  # ~331px each side
    font = _get_pil_font(13)
    font_sm = _get_pil_font(11)

    for s_idx in range(0, len(selected_clusters), cells_per_sheet):
        chunk = selected_clusters[s_idx : s_idx + cells_per_sheet]
        n_cells = len(chunk)
        n_cols = min(cols, n_cells)
        n_rows = math.ceil(n_cells / n_cols)
        sheet_w = n_cols * cell_w
        sheet_h = n_rows * cell_h
        canvas = np.full((sheet_h, sheet_w, 3), 245, dtype=np.uint8)

        for idx, cl in enumerate(chunk):
            r_i, c_i = divmod(idx, n_cols)
            ox, oy = c_i * cell_w, r_i * cell_h
            bx0, by0, bx1, by1 = [float(v) for v in cl["bbox"]]
            bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)

            # --- Left sub-panel: Context view (wide margin >= 110px or 1.3x size) ---
            ctx_pad = max(110.0, min(320.0, max(bw, bh) * 1.15))
            cx0 = max(0, int(math.floor(bx0 - ctx_pad)))
            cy0 = max(0, int(math.floor(by0 - ctx_pad)))
            cx1 = min(W, int(math.ceil(bx1 + ctx_pad)))
            cy1 = min(H, int(math.ceil(by1 + ctx_pad)))
            crop_ctx = gray[cy0:cy1, cx0:cx1]
            sc_ctx = min(sub_w / max(1, cx1 - cx0), sub_h / max(1, cy1 - cy0), 2.0)
            cw_c, ch_c = max(1, int(round((cx1 - cx0) * sc_ctx))), max(1, int(round((cy1 - cy0) * sc_ctx)))
            if sc_ctx < 0.7:
                crop_ctx_vis = cv2.erode(crop_ctx, np.ones((2, 2), np.uint8))
                res_ctx = cv2.resize(crop_ctx_vis, (cw_c, ch_c), interpolation=cv2.INTER_AREA)
            else:
                res_ctx = cv2.resize(crop_ctx, (cw_c, ch_c), interpolation=cv2.INTER_LINEAR)
            ctx_bgr = cv2.cvtColor(res_ctx, cv2.COLOR_GRAY2BGR)
            # Draw green target bbox on context panel
            rx0 = max(0, int(round((bx0 - cx0) * sc_ctx)) - 2)
            ry0 = max(0, int(round((by0 - cy0) * sc_ctx)) - 2)
            rx1 = min(cw_c - 1, int(round((bx1 - cx0) * sc_ctx)) + 2)
            ry1 = min(ch_c - 1, int(round((by1 - cy0) * sc_ctx)) + 2)
            cv2.rectangle(ctx_bgr, (rx0, ry0), (rx1, ry1), (30, 175, 45), 2)

            left_box = np.full((sub_h, sub_w, 3), 255, dtype=np.uint8)
            px_off = (sub_w - cw_c) // 2
            py_off = (sub_h - ch_c) // 2
            left_box[py_off : py_off + ch_c, px_off : px_off + cw_c] = ctx_bgr
            cv2.rectangle(left_box, (0, 0), (sub_w - 1, sub_h - 1), (185, 185, 185), 1)
            cv2.putText(left_box, "CONTEXT", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (25, 130, 35), 1, cv2.LINE_AA)

            # --- Right sub-panel: Zoomed cluster highlight ---
            z_pad = max(24.0, min(70.0, max(bw, bh) * 0.25))
            zx0 = max(0, int(math.floor(bx0 - z_pad)))
            zy0 = max(0, int(math.floor(by0 - z_pad)))
            zx1 = min(W, int(math.ceil(bx1 + z_pad)))
            zy1 = min(H, int(math.ceil(by1 + z_pad)))
            crop_z = gray[zy0:zy1, zx0:zx1]
            sc_z = min(sub_w / max(1, zx1 - zx0), sub_h / max(1, zy1 - zy0), 3.0)
            zw_c, zh_c = max(1, int(round((zx1 - zx0) * sc_z))), max(1, int(round((zy1 - zy0) * sc_z)))
            res_z = cv2.resize(crop_z, (zw_c, zh_c), interpolation=cv2.INTER_AREA if sc_z < 1.0 else cv2.INTER_NEAREST)
            faint_z = np.clip(res_z.astype(np.float32) * 0.45 + 140.0, 0, 255).astype(np.uint8)
            z_bgr = cv2.cvtColor(faint_z, cv2.COLOR_GRAY2BGR)

            # Draw neighboring non-cluster primitives in soft steel-blue
            cl_pid_set = set(cl.get("prim_ids", []))
            for p in prims:
                if p.get("deleted") or p["id"] in cl_pid_set:
                    continue
                pb = p["bbox"]
                if pb[2] < zx0 or pb[0] > zx1 or pb[3] < zy0 or pb[1] > zy1:
                    continue
                draw_prim(z_bgr, p, float(zx0), float(zy0), sc_z, (205, 185, 155), thick=1)
            # Draw target cluster primitives in bold vivid red/magenta
            for pid in cl.get("prim_ids", []):
                p = prim_by_id.get(pid)
                if p and not p.get("deleted"):
                    draw_prim(z_bgr, p, float(zx0), float(zy0), sc_z, (35, 25, 235), thick=2)

            right_box = np.full((sub_h, sub_w, 3), 255, dtype=np.uint8)
            rx_off = (sub_w - zw_c) // 2
            ry_off = (sub_h - zh_c) // 2
            right_box[ry_off : ry_off + zh_c, rx_off : rx_off + zw_c] = z_bgr
            cv2.rectangle(right_box, (0, 0), (sub_w - 1, sub_h - 1), (185, 185, 185), 1)
            cv2.putText(right_box, f"TARGET {cl['id']} (RED)", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (25, 20, 210), 1, cv2.LINE_AA)

            # Paste into cell
            canvas[oy + hdr_h : oy + hdr_h + sub_h, ox + 6 : ox + 6 + sub_w] = left_box
            canvas[oy + hdr_h : oy + hdr_h + sub_h, ox + 12 + sub_w : ox + 12 + 2 * sub_w] = right_box
            cv2.rectangle(canvas, (ox + 2, oy + 2), (ox + cell_w - 3, oy + cell_h - 3), (140, 140, 140), 1)

        # Render crisp UTF-8/CJK header text with PIL
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        for idx, cl in enumerate(chunk):
            r_i, c_i = divmod(idx, n_cols)
            ox, oy = c_i * cell_w, r_i * cell_h
            types = cl.get("types") or {}
            t_str = ",".join(f"{v}{k[0].upper()}" for k, v in sorted(types.items()))
            cur_sem = cl.get("current_semantic") or cl.get("semantic") or "<unlabeled>"
            hints_raw = cl.get("top3_hints") or cl.get("ai_hints") or []
            hint_parts = []
            for h in hints_raw[:3]:
                if isinstance(h, dict):
                    hint_parts.append(f"{h.get('semantic')}({float(h.get('score', 0)):.2f})")
                else:
                    hint_parts.append(str(h))
            near_txts = [str(t) for t in (cl.get("near_texts") or [])[:4]]
            line1 = f"{cl['id']} | n={cl.get('count', len(cl.get('prim_ids', [])))} ({t_str}) | cur={cur_sem}"
            if hint_parts:
                line1 += f" | hints: {', '.join(hint_parts)}"
            line2 = f"bbox={[int(round(v)) for v in cl['bbox']]} | txt: {' / '.join(near_txts) if near_txts else '-'}"
            draw.rectangle([ox + 3, oy + 3, ox + cell_w - 4, oy + hdr_h - 1], fill=(236, 240, 248))
            draw.text((ox + 8, oy + 4), line1[:95], fill=(20, 25, 45), font=font)
            draw.text((ox + 8, oy + 21), line2[:105], fill=(65, 75, 95), font=font_sm)

        sheet_num = len(sheets) + 1
        out_p = out_dir / f"vlm_sheet_{sheet_num}.png"
        pil_img.save(out_p)
        sheets.append(
            {
                "sheet_index": sheet_num,
                "image_path": str(out_p),
                "cluster_ids": [c["id"] for c in chunk],
                "clusters": chunk,
            }
        )
    return sheets


def render_hunt_region_image(
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    bbox: list[float] | tuple[float, float, float, float],
    out_path: Path,
    *,
    hunt_id: str,
    zone_type: str,
    target_classes: list[str],
    trigger_texts: list[str],
    panel_size: int = 768,
) -> dict[str, Any]:
    """Render TWO pixel-aligned, full-bleed Hunt ROI images (RAW INK & CURRENT SEMANTICS).

    Both images fill 100% of their frame with the exact crop `bbox = [x0, y0, x1, y1]`
    (zero outer margins, zero side-by-side split) so a VLM's native 0..1000 image coordinate
    space aligns 1-to-1 with the drawn 0..1000 grid lines and projects back with sub-8px accuracy.
    """
    H, W = gray.shape
    x0 = max(0, int(math.floor(float(bbox[0]))))
    y0 = max(0, int(math.floor(float(bbox[1]))))
    x1 = min(W, int(math.ceil(float(bbox[2]))))
    y1 = min(H, int(math.ceil(float(bbox[3]))))
    cw = max(16, x1 - x0)
    ch = max(16, y1 - y0)

    scale = min(panel_size / cw, panel_size / ch, 2.2)
    pw = max(220, int(round(cw * scale)))
    ph = max(220, int(round(ch * scale)))

    crop_g = gray[y0:y1, x0:x1]
    if scale < 0.75:
        crop_vis = cv2.erode(crop_g, np.ones((2, 2), np.uint8))
        res_raw = cv2.resize(crop_vis, (pw, ph), interpolation=cv2.INTER_AREA)
    else:
        res_raw = cv2.resize(crop_g, (pw, ph), interpolation=cv2.INTER_LINEAR if scale < 1.0 else cv2.INTER_NEAREST)

    raw_bgr = cv2.cvtColor(res_raw, cv2.COLOR_GRAY2BGR)
    faint = np.clip(res_raw.astype(np.float32) * 0.35 + 165.0, 0, 255).astype(np.uint8)
    sem_bgr = cv2.cvtColor(faint, cv2.COLOR_GRAY2BGR)

    # Draw primitives on SEM image: labeled in SEM_COLORS, unlabeled in dark charcoal so missing objects POP!
    unlabeled_cnt = 0
    wall_cnt = 0
    present_sems: collections.Counter[str] = collections.Counter()
    for p in prims:
        if p.get("deleted"):
            continue
        pb = p["bbox"]
        if pb[2] < x0 or pb[0] > x1 or pb[3] < y0 or pb[1] > y1:
            continue
        sem = (p.get("semantic") or "").strip()
        present_sems[sem] += 1
        if not sem:
            unlabeled_cnt += 1
            draw_prim(sem_bgr, p, float(x0), float(y0), scale, (25, 25, 25), thick=2)
        else:
            if sem == "wall":
                wall_cnt += 1
            rgb = SEM_COLORS.get(sem, (130, 130, 130))
            draw_prim(sem_bgr, p, float(x0), float(y0), scale, (rgb[2], rgb[1], rgb[0]), thick=2)

    # Overlay crisp subtle full-bleed 0..1000 grid INSIDE both images (ZERO margin shift!)
    def _overlay_fullbleed_grid(img_bgr: np.ndarray) -> np.ndarray:
        out = img_bgr.copy()
        for step in range(100, 1000, 100):
            gx = int(round((step / 1000.0) * (pw - 1)))
            gy = int(round((step / 1000.0) * (ph - 1)))
            col = (210, 232, 242) if (step % 200 == 0) else (234, 243, 247)
            cv2.line(out, (gx, 0), (gx, ph - 1), col, 1)
            cv2.line(out, (0, gy), (pw - 1, gy), col, 1)
            if step % 200 == 0:
                cv2.putText(out, str(step), (max(2, gx - 12), 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (55, 110, 150), 1, cv2.LINE_AA)
                cv2.putText(out, str(step), (3, min(ph - 4, gy + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (55, 110, 150), 1, cv2.LINE_AA)
        return out

    raw_final = _overlay_fullbleed_grid(raw_bgr)
    sem_final = _overlay_fullbleed_grid(sem_bgr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem_path = out_path.with_name(out_path.stem + "_sem" + out_path.suffix)
    cv2.imwrite(str(out_path), raw_final)
    cv2.imwrite(str(sem_path), sem_final)
    return {
        "hunt_id": hunt_id,
        "zone_type": zone_type,
        "bbox": [x0, y0, x1, y1],
        "image_path": str(out_path),
        "sem_image_path": str(sem_path),
        "target_classes": list(target_classes),
        "trigger_texts": list(trigger_texts[:8]),
        "unlabeled_count": unlabeled_cnt,
        "wall_count": wall_cnt,
        "present_semantics": {k: v for k, v in present_sems.items() if k},
    }


def render_inspect_region(
    gray: np.ndarray,
    prims: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    out_path: Path,
    mode: str = "clusters",
    region: list[float] | None = None,
    cluster_ids: list[str] | None = None,
    show_semantics: bool = False,
    max_side: int = 1600,
) -> dict[str, Any]:
    """Render a Set-of-Mark crop for targeted visual inspection."""
    H, W = gray.shape
    if cluster_ids:
        sel = [c for c in clusters if c["id"] in set(cluster_ids)]
        if sel:
            x0 = max(0, int(min(c["bbox"][0] for c in sel) - 90))
            y0 = max(0, int(min(c["bbox"][1] for c in sel) - 90))
            x1 = min(W, int(max(c["bbox"][2] for c in sel) + 90))
            y1 = min(H, int(max(c["bbox"][3] for c in sel) + 90))
        else:
            x0, y0, x1, y1 = 0, 0, W, H
    elif region and len(region) == 4:
        x0 = max(0, int(region[0]))
        y0 = max(0, int(region[1]))
        x1 = min(W, int(region[2]))
        y1 = min(H, int(region[3]))
    else:
        x0, y0, x1, y1 = 0, 0, W, H

    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    scale = min(max_side / max(cw, ch), 2.5 if (region or cluster_ids) else 1.0)
    out_w, out_h = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))

    crop_g = gray[y0:y1, x0:x1]
    crop_small = cv2.resize(crop_g, (out_w, out_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
    if mode == "zoom" and not show_semantics:
        vis = cv2.cvtColor(crop_small, cv2.COLOR_GRAY2BGR)
    else:
        faint = np.clip(crop_small.astype(np.float32) * 0.45 + 140.0, 0, 255).astype(np.uint8)
        vis = cv2.cvtColor(faint, cv2.COLOR_GRAY2BGR)
    _draw_ruler_grid(vis, x0, y0, x1, y1, scale)

    visible_clusters = []
    if mode in ("clusters", "overview") or show_semantics:
        cl_by_id = {c["id"]: idx for idx, c in enumerate(clusters)}
        want_ids = set(cluster_ids) if cluster_ids else None
        for p in prims:
            if p.get("deleted"):
                continue
            bx0, by0, bx1, by1 = p["bbox"]
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
                continue
            cid = p.get("cluster_id", "")
            if want_ids and cid not in want_ids:
                continue
            if show_semantics:
                rgb = SEM_COLORS.get(p.get("semantic", ""), (120, 120, 120))
            else:
                rgb = PALETTE[cl_by_id.get(cid, 0) % len(PALETTE)]
            draw_prim(vis, p, float(x0), float(y0), scale, (rgb[2], rgb[1], rgb[0]), thick=2)

        for idx, c in enumerate(clusters):
            bx0, by0, bx1, by1 = c["bbox"]
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
                continue
            if want_ids and c["id"] not in want_ids:
                continue
            visible_clusters.append(
                {
                    "id": c["id"],
                    "semantic": c.get("semantic", ""),
                    "count": c.get("count", len(c.get("prim_ids", []))),
                    "types": c.get("types", {}),
                    "bbox": c["bbox"],
                    "near_texts": c.get("near_texts", [])[:4],
                    **({"ai_hints": c["ai_hints"]} if c.get("ai_hints") else {}),
                }
            )
            if not show_semantics and c["id"].startswith("C") and c["id"][1:].isdigit():
                rgb = PALETTE[idx % len(PALETTE)]
                bgr = (rgb[2], rgb[1], rgb[0])
                rx0, ry0 = max(0, int((bx0 - x0) * scale)), max(0, int((by0 - y0) * scale))
                rx1, ry1 = min(out_w - 1, int((bx1 - x0) * scale)), min(out_h - 1, int((by1 - y0) * scale))
                cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), bgr, 1)
                tag = f"{c['id']}:{c['semantic']}" if c.get("semantic") else c["id"]
                tx, ty = max(2, rx0), max(16, ry0 - 3)
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                cv2.rectangle(vis, (tx - 1, ty - th - 2), (tx + tw + 3, ty + 2), (255, 255, 255), -1)
                cv2.putText(vis, tag, (tx + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bgr, 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), vis)
    return {
        "region": [x0, y0, x1, y1],
        "scale": round(scale, 3),
        "visible_cluster_count": len(visible_clusters),
        "visible_clusters": visible_clusters[:40],
    }


def apply_edits(
    prims: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    texts: list[dict[str, Any]],
    *,
    drop_classes: list[str] | None = None,
    reclassify_classes: dict[str, str] | None = None,
    cluster_labels: dict[str, str] | None = None,
    prim_labels: dict[int, str] | None = None,
    box_labels: list[dict[str, Any]] | None = None,
    delete_cluster_ids: list[str] | None = None,
    extra_primitives: list[dict[str, Any]] | None = None,
    text_edits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply structured semantic & text edits deterministically in-place and return a compact changelog."""
    stats = {
        "dropped_classes": [],
        "reclassified_classes": {},
        "clusters_updated": 0,
        "prims_updated": 0,
        "box_prims_updated": 0,
        "clusters_deleted": 0,
        "extra_prims_added": 0,
        "texts_deleted": 0,
        "texts_updated": 0,
        "texts_added": 0,
    }

    prim_by_id = {p["id"]: p for p in prims}
    cl_by_id = {c["id"]: c for c in clusters}

    # 1. Drop false-positive classes globally
    if drop_classes:
        drop_set = {s.strip() for s in drop_classes if isinstance(s, str) and s.strip() in TARGET_SEMANTICS}
        if drop_set:
            for p in prims:
                if p.get("semantic") in drop_set:
                    p["semantic"] = ""
            for c in clusters:
                if c.get("semantic") in drop_set:
                    c["semantic"] = ""
            stats["dropped_classes"] = sorted(drop_set)

    # 2. Reclassify whole classes (e.g. concrete_beam -> steel_beam)
    if reclassify_classes:
        for old_cls, new_cls in reclassify_classes.items():
            old_s = (old_cls or "").strip()
            new_s = (new_cls or "").strip()
            if old_s not in TARGET_SEMANTICS:
                continue
            if new_s and new_s not in VALID_SEMANTICS:
                continue
            if old_s == new_s:
                continue
            changed = 0
            for p in prims:
                if p.get("semantic") == old_s:
                    p["semantic"] = new_s
                    changed += 1
            for c in clusters:
                if c.get("semantic") == old_s:
                    c["semantic"] = new_s
            if changed:
                stats["reclassified_classes"][old_s] = new_s

    # 3. Cluster-level semantic labels
    if cluster_labels:
        for cid, raw_sem in cluster_labels.items():
            if cid not in cl_by_id:
                continue
            sem = (raw_sem or "").strip()
            if sem and sem not in VALID_SEMANTICS:
                continue
            cl = cl_by_id[cid]
            cl["semantic"] = sem
            for pid in cl.get("prim_ids", []):
                p = prim_by_id.get(pid)
                if p is not None:
                    p["semantic"] = sem
            stats["clusters_updated"] += 1

    # 3b. Per-primitive semantic labels (used for geometrically filtered mixed clusters)
    if prim_labels:
        for raw_pid, raw_sem in prim_labels.items():
            pid = int(raw_pid)
            p = prim_by_id.get(pid)
            if p is None or p.get("deleted"):
                continue
            sem = (raw_sem or "").strip()
            if sem and sem not in VALID_SEMANTICS:
                continue
            p["semantic"] = sem
            stats["prims_updated"] += 1

    # 4. Delete noisy clusters
    if delete_cluster_ids:
        for cid in delete_cluster_ids:
            cl = cl_by_id.get(cid)
            if not cl:
                continue
            for pid in cl.get("prim_ids", []):
                p = prim_by_id.get(pid)
                if p is not None:
                    p["deleted"] = True
            stats["clusters_deleted"] += 1

    # 5. Spatial box rules (ordered)
    if box_labels:
        for rule in box_labels:
            if not isinstance(rule, dict):
                continue
            sem = (rule.get("semantic") or "").strip()
            if sem and sem not in VALID_SEMANTICS:
                continue
            bbox = rule.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in bbox]
            if bx0 > bx1:
                bx0, bx1 = bx1, bx0
            if by0 > by1:
                by0, by1 = by1, by0
            types = set(rule.get("types") or ["line", "arc", "circle"])
            only_unlabeled = bool(rule.get("only_unlabeled", False))
            full_contain = bool(rule.get("full_contain", False))
            min_len = float(rule.get("min_length", 0.0))
            max_len = float(rule.get("max_length", 1e9))
            overwrite_classes = set(rule.get("overwrite_classes") or [])

            for p in prims:
                if p.get("deleted") or p["type"] not in types:
                    continue
                cur_s = (p.get("semantic") or "").strip()
                if only_unlabeled and cur_s and cur_s not in overwrite_classes:
                    continue
                if overwrite_classes and cur_s and cur_s not in overwrite_classes:
                    continue
                px0, py0, px1, py1 = p["bbox"]
                if full_contain:
                    hit = px0 >= bx0 - 4.0 and px1 <= bx1 + 4.0 and py0 >= by0 - 4.0 and py1 <= by1 + 4.0
                else:
                    cx, cy = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
                    hit = bx0 <= cx <= bx1 and by0 <= cy <= by1
                if not hit:
                    continue
                if p["type"] == "line" and not (min_len <= float(p.get("length", 0.0)) <= max_len):
                    continue
                p["semantic"] = sem
                stats["box_prims_updated"] += 1

    # 6. Extra primitives
    if extra_primitives:
        next_id = (max((p["id"] for p in prims), default=-1) + 1)
        for ep in extra_primitives:
            if not isinstance(ep, dict):
                continue
            t = ep.get("type")
            if t not in ("line", "arc", "circle"):
                continue
            ep_copy = dict(ep)
            sem = (ep_copy.get("semantic") or "").strip()
            ep_copy["semantic"] = sem if sem in VALID_SEMANTICS else ""
            if t == "line":
                if not _is_finite(ep_copy.get("x1"), ep_copy.get("y1"), ep_copy.get("x2"), ep_copy.get("y2")):
                    continue
                L = math.hypot(ep_copy["x2"] - ep_copy["x1"], ep_copy["y2"] - ep_copy["y1"])
                if L < 0.2:
                    continue
                ep_copy["length"] = round(L, 1)
            elif t == "circle":
                if not _is_finite(ep_copy.get("cx"), ep_copy.get("cy"), ep_copy.get("r")) or ep_copy["r"] < 0.2:
                    continue
            elif t == "arc":
                if not _is_finite(ep_copy.get("sx"), ep_copy.get("sy"), ep_copy.get("ex"), ep_copy.get("ey"), ep_copy.get("r")):
                    continue
                if ep_copy["r"] < 0.2 or math.hypot(ep_copy["ex"] - ep_copy["sx"], ep_copy["ey"] - ep_copy["sy"]) < 0.2:
                    continue
                ep_copy.setdefault("large", 0)
                ep_copy.setdefault("sweep", 1)
            ep_copy["id"] = next_id
            next_id += 1
            ep_copy["bbox"] = _prim_bbox(ep_copy)
            prims.append(ep_copy)
            prim_by_id[ep_copy["id"]] = ep_copy
            stats["extra_prims_added"] += 1

    # 7. Text edits
    if text_edits:
        tmap = {t["id"]: t for t in texts}
        for ed in text_edits:
            if not isinstance(ed, dict):
                continue
            act = (ed.get("action") or "update").strip().lower()
            tid = ed.get("id")
            if act == "delete" and tid in tmap:
                if not tmap[tid].get("deleted"):
                    tmap[tid]["deleted"] = True
                    stats["texts_deleted"] += 1
            elif act == "update" and tid in tmap:
                item = tmap[tid]
                old_txt = item.get("text", "")
                changed = False
                for k in ("text", "font_size", "angle", "tight", "x", "y", "chars"):
                    if k in ed and ed[k] is not None:
                        val = ed[k]
                        if k == "text":
                            val = str(val).strip()
                            if not val:
                                continue
                        item[k] = val
                        changed = True
                # Critical: if VLM changed the text string without providing new per-char positions,
                # drop stale `chars` so the compiler emits the updated string from `tight`!
                if "text" in ed and item.get("text") != old_txt and "chars" not in ed:
                    item.pop("chars", None)
                if changed:
                    stats["texts_updated"] += 1
            elif act == "add":
                txt = str(ed.get("text") or "").strip()
                if not txt:
                    continue
                nt: dict[str, Any] = {
                    "id": f"T{len(texts)}",
                    "text": txt,
                    "score": 1.0,
                    "angle": float(ed.get("angle", 0.0)),
                    "font_size": float(ed.get("font_size", 20.0)),
                }
                if ed.get("tight") and len(ed["tight"]) == 4:
                    nt["tight"] = [float(v) for v in ed["tight"]]
                    nt["cx"] = 0.5 * (nt["tight"][0] + nt["tight"][2])
                    nt["cy"] = 0.5 * (nt["tight"][1] + nt["tight"][3])
                elif _is_finite(ed.get("x"), ed.get("y")):
                    nt["x"] = float(ed["x"])
                    nt["y"] = float(ed["y"])
                    nt["cx"], nt["cy"] = nt["x"], nt["y"]
                else:
                    continue
                texts.append(nt)
                tmap[nt["id"]] = nt
                stats["texts_added"] += 1

    return stats


def _emit_char_svg(ch: str, cx: float, cy: float, fs: float, ang: float, is_baseline: bool = False) -> str | None:
    if not ch or ch.isspace():
        return None
    if not _is_finite(cx, cy, fs, ang) or fs < 2.0:
        return None
    if is_baseline:
        ax, ay = cx, cy
    else:
        rad = math.radians(ang)
        ax = cx - 0.35 * fs * math.sin(rad)
        ay = cy + 0.35 * fs * math.cos(rad)
    tr = f' transform="rotate({ang:.1f} {ax:.1f} {ay:.1f})"' if abs(ang) > 0.5 else ""
    return (
        f'  <text x="{ax:.1f}" y="{ay:.1f}" font-size="{fs:.1f}" '
        f'text-anchor="middle" fill="black" stroke="none"{tr}>{html.escape(ch)}</text>'
    )


def emit_svg_v4(
    W: int,
    H: int,
    prims: list[dict[str, Any]],
    texts: list[dict[str, Any]],
    out_path: Path,
    *,
    unlabeled_as_annotation: bool = True,
) -> dict[str, int]:
    """Emit strict competition-compliant UTF-8 SVG supporting ocr_v4 per-char placements."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" stroke="black" stroke-width="1.5" fill="none">',
    ]
    counts: collections.Counter[str] = collections.Counter()

    for p in prims:
        if p.get("deleted"):
            continue
        sem = (p.get("semantic") or "").strip()
        if sem in TARGET_SEMANTICS:
            sem_attr = f' data-semantic-name="{sem}"'
        elif sem == "annotation" or unlabeled_as_annotation:
            sem_attr = ' data-semantic-name="annotation"'
        else:
            sem_attr = ""

        t = p.get("type")
        if t == "line":
            x1, y1, x2, y2 = p.get("x1"), p.get("y1"), p.get("x2"), p.get("y2")
            if not _is_finite(x1, y1, x2, y2) or math.hypot(x2 - x1, y2 - y1) < 0.2:
                continue
            lines.append(f'  <line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}"{sem_attr}/>')
            counts["line"] += 1
        elif t == "arc":
            sx, sy, ex, ey, r = p.get("sx"), p.get("sy"), p.get("ex"), p.get("ey"), p.get("r")
            if not _is_finite(sx, sy, ex, ey, r) or r < 0.2:
                continue
            chord = math.hypot(ex - sx, ey - sy)
            if chord < 0.2:
                continue
            # Ensure radius is >= half chord so SVG arc is mathematically well-defined
            r_safe = max(float(r), 0.5 * chord + 0.05)
            large = 1 if int(p.get("large", 0)) else 0
            sweep = 1 if int(p.get("sweep", 1)) else 0
            lines.append(
                f'  <path d="M {sx:.1f} {sy:.1f} A {r_safe:.1f} {r_safe:.1f} 0 {large} {sweep} {ex:.1f} {ey:.1f}"{sem_attr}/>'
            )
            counts["arc"] += 1
        elif t == "circle":
            cx, cy, r = p.get("cx"), p.get("cy"), p.get("r")
            if not _is_finite(cx, cy, r) or r < 0.2:
                continue
            lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}"{sem_attr}/>')
            counts["circle"] += 1

    for d in texts:
        if d.get("deleted"):
            continue
        # 1. Preferred: per-character placements from ocr_v4
        chars = d.get("chars")
        if isinstance(chars, list) and chars:
            default_fs = float(d.get("font_size") or 16.0)
            default_ang = float(d.get("angle", 0.0))
            emitted_any = False
            for c in chars:
                if not isinstance(c, dict):
                    continue
                ch = str(c.get("ch", ""))
                if not ch or ch.isspace():
                    continue
                fs = float(c.get("font_size") or default_fs)
                ang = float(c.get("angle", default_ang))
                if "cx" in c and "cy" in c:
                    tag = _emit_char_svg(ch, float(c["cx"]), float(c["cy"]), fs, ang, is_baseline=False)
                elif "x" in c and "y" in c:
                    tag = _emit_char_svg(ch, float(c["x"]), float(c["y"]), fs, ang, is_baseline=True)
                else:
                    continue
                if tag:
                    lines.append(tag)
                    counts["text"] += 1
                    emitted_any = True
            if emitted_any:
                continue

        # 2. Fallback: tight bbox uniform placement (handles 0, -90, +90, and arbitrary angles)
        txt = (d.get("text") or "").strip()
        if not txt:
            continue
        ang = float(d.get("angle", 0.0))
        if "tight" in d and isinstance(d["tight"], (list, tuple)) and len(d["tight"]) == 4:
            tx0, ty0, tx1, ty1 = [float(v) for v in d["tight"]]
            bw_t = max(4.0, tx1 - tx0)
            bh_t = max(4.0, ty1 - ty0)
            n = len(txt)
            # Normalize angle into (-180, 180]
            ang_norm = ((ang + 180.0) % 360.0) - 180.0
            if abs(ang_norm) < 20.0:
                fs = float(d.get("font_size") or max(6.0, bh_t) * 1.15)
                step = bw_t / n
                cy_mid = 0.5 * (ty0 + ty1)
                for k, ch in enumerate(txt):
                    tag = _emit_char_svg(ch, tx0 + (k + 0.5) * step, cy_mid, fs, 0.0, is_baseline=False)
                    if tag:
                        lines.append(tag)
                        counts["text"] += 1
            elif abs(ang_norm + 90.0) < 20.0:
                fs = float(d.get("font_size") or max(6.0, bw_t) * 1.15)
                step = bh_t / n
                cx_mid = 0.5 * (tx0 + tx1)
                for k, ch in enumerate(txt):
                    tag = _emit_char_svg(ch, cx_mid, ty1 - (k + 0.5) * step, fs, -90.0, is_baseline=False)
                    if tag:
                        lines.append(tag)
                        counts["text"] += 1
            elif abs(ang_norm - 90.0) < 20.0:
                fs = float(d.get("font_size") or max(6.0, bw_t) * 1.15)
                step = bh_t / n
                cx_mid = 0.5 * (tx0 + tx1)
                for k, ch in enumerate(txt):
                    tag = _emit_char_svg(ch, cx_mid, ty0 + (k + 0.5) * step, fs, 90.0, is_baseline=False)
                    if tag:
                        lines.append(tag)
                        counts["text"] += 1
            else:
                fs = float(d.get("font_size") or max(6.0, min(bw_t, bh_t)) * 1.0)
                rad = math.radians(ang_norm)
                ux, uy = math.cos(rad), math.sin(rad)
                span_len = max(fs, math.hypot(bw_t, bh_t) - fs * 0.5)
                cx0, cy0 = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
                for k, ch in enumerate(txt):
                    t_off = ((k + 0.5) / n - 0.5) * span_len
                    tag = _emit_char_svg(ch, cx0 + t_off * ux, cy0 + t_off * uy, fs, ang_norm, is_baseline=False)
                    if tag:
                        lines.append(tag)
                        counts["text"] += 1
        elif _is_finite(d.get("x"), d.get("y")):
            x, y = float(d["x"]), float(d["y"])
            fs = float(d.get("font_size", 20.0))
            tr = f' transform="rotate({ang:.1f} {x:.1f} {y:.1f})"' if abs(ang) > 0.5 else ""
            lines.append(
                f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{fs:.1f}" fill="black" stroke="none"{tr}>{html.escape(txt)}</text>'
            )
            counts["text"] += 1

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(counts)


def verify_svg_v4(
    svg_path: Path,
    gray_inp: np.ndarray,
    work_dir: Path,
    *,
    prims: list[dict[str, Any]] | None = None,
    tmask: np.ndarray | None = None,
    render_images: bool = True,
) -> dict[str, Any]:
    """Deterministic spec validation + CairoSVG 4px render verification + visual diagnostic maps."""
    H, W = gray_inp.shape
    raw_text = svg_path.read_text(encoding="utf-8")
    violations: list[str] = []

    if "data:image" in raw_text:
        violations.append("Forbidden data:image embedded bitmap")
    if re.search(r"@import|url\(\s*['\"]?(?:https?:|file:|data:|//)", raw_text, re.I):
        violations.append("Forbidden external resource reference")

    try:
        root = ET.fromstring(raw_text)
    except ET.ParseError as e:
        return {
            "strict_valid": False,
            "violations": [f"XML parse error: {e}"],
            "warnings": [],
            "rendered_geo_4px": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            "semantic_counts": {},
            "target_classes_used": [],
            "top_residual_hotspots": [],
            "semantic_map_image": None,
            "hotspots_image": None,
        }

    if root.tag != "{http://www.w3.org/2000/svg}svg":
        violations.append(f"Invalid root tag: {root.tag}")
    if root.attrib.get("width") != str(W) or root.attrib.get("height") != str(H):
        violations.append(f"width/height mismatch: got {root.attrib.get('width')}x{root.attrib.get('height')}, expected {W}x{H}")
    if root.attrib.get("viewBox") != f"0 0 {W} {H}":
        violations.append(f"viewBox mismatch: got '{root.attrib.get('viewBox')}', expected '0 0 {W} {H}'")

    sem_counts: collections.Counter[str] = collections.Counter()
    invalid_sems: set[str] = set()
    forbidden_tags: set[str] = set()
    geo_root = ET.fromstring(raw_text)
    for el in list(geo_root):
        tag = el.tag.split("}")[-1]
        if tag == "text":
            geo_root.remove(el)
        elif tag in ("line", "path", "circle"):
            sn = el.attrib.get("data-semantic-name", "")
            if sn and sn not in VALID_SEMANTICS:
                invalid_sems.add(sn)
            sem_counts[sn or "<unlabeled>"] += 1
        elif tag in ("image", "feImage"):
            forbidden_tags.add(tag)

    if forbidden_tags:
        violations.append(f"Forbidden tags: {sorted(forbidden_tags)}")
    if invalid_sems:
        violations.append(f"Invalid semantic names: {sorted(invalid_sems)}")

    # Render geometry-only SVG via CairoSVG
    geo_bytes = ET.tostring(geo_root, encoding="utf-8")
    png_bytes = cairosvg.svg2png(bytestring=geo_bytes, output_width=W, output_height=H, background_color="white")
    pred_geo = np.array(Image.open(io.BytesIO(png_bytes)).convert("L")) < 220

    if tmask is None:
        mask_p = work_dir / "text_mask.png"
        tmask_bool = (cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) > 127) if mask_p.is_file() else np.zeros((H, W), dtype=bool)
    else:
        tmask_bool = tmask.astype(bool)
    inp_geo = (gray_inp < 200) & (~tmask_bool)

    dt_inp = distance_transform_edt(~inp_geo)
    dt_pred = distance_transform_edt(~pred_geo)
    pred_px = int(pred_geo.sum())
    inp_px = int(inp_geo.sum())
    prec = float((dt_inp[pred_geo] <= 4.0).mean()) if pred_px > 0 else 0.0
    rec = float((dt_pred[inp_geo] <= 4.0).mean()) if inp_px > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Top-4 worst residual hotspot blocks (360x360)
    miss_mask = inp_geo & (dt_pred > 4.0)
    extra_mask = pred_geo & (dt_inp > 4.0)
    grid_sz = 360
    hotspots = []
    for gy in range(0, H, grid_sz):
        for gx in range(0, W, grid_sz):
            ey, ex = min(H, gy + grid_sz), min(W, gx + grid_sz)
            m_cnt = int(miss_mask[gy:ey, gx:ex].sum())
            e_cnt = int(extra_mask[gy:ey, gx:ex].sum())
            if m_cnt + e_cnt >= 25:
                hotspots.append((m_cnt + e_cnt, m_cnt, e_cnt, gx, gy, ex, ey))
    hotspots.sort(reverse=True)
    top_hot = hotspots[:4]

    sem_img_path: str | None = None
    hot_img_path: str | None = None
    if render_images:
        if prims is not None:
            sem_p = work_dir / "verify_semantics.png"
            render_semantic_overview(gray_inp, prims, sem_p)
            sem_img_path = str(sem_p)
        if top_hot:
            cell = 380
            sheet = np.full((cell * 2, cell * 2, 3), 255, dtype=np.uint8)
            for idx, (_tot, mc, ec, gx, gy, ex, ey) in enumerate(top_hot):
                r_i, c_i = divmod(idx, 2)
                sub_inp = inp_geo[gy:ey, gx:ex]
                sub_pred = pred_geo[gy:ey, gx:ex]
                patch = np.full((ey - gy, ex - gx, 3), 255, dtype=np.uint8)
                patch[sub_inp & sub_pred] = [30, 30, 30]
                patch[sub_inp & (~sub_pred)] = [50, 50, 235]  # Red = missed
                patch[(~sub_inp) & sub_pred] = [235, 110, 30]  # Blue = extra
                p_res = cv2.resize(patch, (cell - 4, cell - 26), interpolation=cv2.INTER_NEAREST)
                oy, ox = r_i * cell, c_i * cell
                sheet[oy + 24 : oy + cell - 2, ox + 2 : ox + cell - 2] = p_res
                cv2.rectangle(sheet, (ox, oy), (ox + cell - 1, oy + cell - 1), (160, 160, 160), 1)
                cv2.putText(
                    sheet,
                    f"Hotspot {idx + 1} [{gx},{gy}-{ex},{ey}] miss={mc} extra={ec}",
                    (ox + 6, oy + 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (20, 20, 20),
                    1,
                    cv2.LINE_AA,
                )
            hot_p = work_dir / "verify_hotspots.png"
            cv2.imwrite(str(hot_p), sheet)
            hot_img_path = str(hot_p)

    # Compute unlabeled / target statistics
    total_geo = max(1, sum(sem_counts.values()))
    target_sems = sorted(k for k in sem_counts if k in TARGET_SEMANTICS)
    target_total = sum(sem_counts[k] for k in target_sems)
    unlabeled_or_ann = total_geo - target_total

    warnings: list[str] = []
    if f1 < 0.96:
        warnings.append(f"Low 4px rendered geometry F1 ({f1 * 100:.2f}%): inspect residual hotspots.")
    if not target_sems:
        warnings.append("Zero target semantic classes labeled (all primitives are annotation/unlabeled).")
    if unlabeled_or_ann / total_geo > 0.55:
        warnings.append(f"High non-target primitive ratio ({unlabeled_or_ann}/{total_geo} = {unlabeled_or_ann / total_geo * 100:.1f}%).")
    if sem_counts.get("wall", 0) > 0.72 * total_geo:
        warnings.append("Over 72% of primitives labeled 'wall' — verify fixtures/doors/windows/beams weren't over-labeled.")

    return {
        "strict_valid": len(violations) == 0,
        "violations": violations,
        "warnings": warnings,
        "rendered_geo_4px": {"precision": round(prec * 100, 2), "recall": round(rec * 100, 2), "f1": round(f1 * 100, 2)},
        "semantic_counts": dict(sem_counts),
        "target_classes_used": target_sems,
        "target_primitive_ratio": round(target_total / total_geo, 3),
        "top_residual_hotspots": [
            {"bbox": [gx, gy, ex, ey], "missed_px": mc, "extra_px": ec} for _tot, mc, ec, gx, gy, ex, ey in top_hot
        ],
        "semantic_map_image": sem_img_path,
        "hotspots_image": hot_img_path,
    }
