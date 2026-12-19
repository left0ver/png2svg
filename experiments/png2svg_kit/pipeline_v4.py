#!/usr/bin/env python3
"""PNG2SVG v4 Unified Pipeline CLI.

Architecture ("Heavy Offline Engine + Fast Parallel VLM Auditor"):
  Stage 1: ocr_v4 (fallback: ocr_tool)       -> texts (+ per-char placements) + text_mask.png + ocr_review.png
  Stage 2: vectorize_v4 (fallback: v3)       -> lines, arcs, circles
  Stage 3: semantic_v4 (fallback: v3)        -> auto_labels, clusters, geo_meta, audit_packet
  Stage 4: vlm_reviewer (optional --vlm)     -> Pass 1 concurrent (Gatekeeper + Contact Sheets + OCR)
  Stage 4b/c: local fixture refinement and verified CAD candidate selection (--no-blocks to disable 4c)
  Stage 5: svg_compiler_v4 + verify_svg_v4   -> strict UTF-8 SVG + 4px CairoSVG check (+ optional Pass 2)

CLI Usage:
  python pipeline_v4.py <image.png> <out.svg> [--no-vlm | --vlm] [--work-dir <dir>]
      [--ocr-ver auto|v4|v3] [--vec-ver auto|v4|v3] [--sem-ver auto|v4|v3]
      [--pass2 auto|always|never] [--max-sheets 4] [--thinking auto|off]
      [--vlm-model <model>] [--summary-json <path>] [--fit-lifts] [--lift-roles]
"""

from __future__ import annotations

import argparse
import collections
import importlib
import json
import math
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from svg_compiler_v4 import (  # noqa: E402
    _prim_bbox,
    apply_edits,
    emit_svg_v4,
    render_inspect_region,
    render_semantic_overview,
    verify_svg_v4,
)
from vlm_reviewer import (  # noqa: E402
    VLMClient,
    build_fallback_audit_packet,
    resolve_vlm_config,
    run_vlm_audit,
    run_vlm_pass2_check,
    should_trigger_pass2,
)


def _try_import(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        return None


def _run_stage1_ocr(
    img_path: Path,
    work_dir: Path,
    ocr_ver: str = "auto",
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any], str]:
    """Run Stage 1 OCR (ocr_v4 preferred, clean fallback to ocr_tool)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    ocr_mod = None
    mod_used = "ocr_tool"
    if ocr_ver in ("auto", "v4"):
        m = _try_import("ocr_v4")
        if m is not None and hasattr(m, "run_cad_ocr_v4"):
            ocr_mod = m
            mod_used = "ocr_v4"
        elif ocr_ver == "v4":
            raise RuntimeError("Requested --ocr-ver v4 but ocr_v4.run_cad_ocr_v4 is not available")
    if ocr_mod is None:
        ocr_mod = importlib.import_module("ocr_tool")
        mod_used = "ocr_tool"

    # Both ocr_tool and ocr_v4 write into `<cwd>/work/`.
    # Avoid nesting `work/work/` by passing `work_dir.parent` when work_dir.name == "work".
    if work_dir.name == "work":
        ocr_cwd = work_dir.parent
        nested_work = work_dir
    else:
        ocr_cwd = work_dir
        nested_work = work_dir / "work"

    if mod_used == "ocr_v4":
        res = ocr_mod.run_cad_ocr_v4(cwd=ocr_cwd, image_path=str(img_path))
    else:
        res = ocr_mod.run_cad_ocr(cwd=ocr_cwd, image_path=str(img_path))

    if not res.get("ok"):
        raise RuntimeError(f"OCR stage failed: {res.get('error')}")

    # Promote artifacts to work_dir root if nested
    if nested_work != work_dir and nested_work.is_dir():
        for fname in ("ocr_texts.json", "text_mask.png", "ocr_review.png"):
            src = nested_work / fname
            dst = work_dir / fname
            if src.is_file():
                shutil.move(str(src), str(dst))
        try:
            if not any(nested_work.iterdir()):
                nested_work.rmdir()
        except OSError:
            pass

    ocr_json_p = work_dir / "ocr_texts.json"
    texts = json.loads(ocr_json_p.read_text(encoding="utf-8")).get("texts", []) if ocr_json_p.is_file() else []
    mask_p = work_dir / "text_mask.png"
    if mask_p.is_file():
        tmask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) > 127
    else:
        img_g = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        tmask = np.zeros(img_g.shape, dtype=bool)
    return texts, tmask, res, mod_used


def _extract_primitives_v3_fallback(
    gray: np.ndarray,
    tmask: np.ndarray,
) -> tuple[list[tuple[float, float, float, float]], list[dict[str, Any]], list[tuple[float, float, float]]]:
    """Run v3 vectorize_tool primitive extraction without its semantic/clustering stage."""
    import sknw
    from skimage.morphology import skeletonize
    import vectorize_tool as vt

    bw_ridge = vt.dark_ridge_mask(gray)
    bw_geo = bw_ridge & (~tmask)
    bw_dil = cv2.dilate((gray < 180).astype(np.uint8) & (~tmask).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    valid_mask = bw_dil | tmask

    ske = skeletonize(bw_geo)
    g = sknw.build_sknw(ske, multi=True, iso=False, ring=True, full=False)
    chains = vt._trace_tangent_continuous_chains(g)

    raw_lines: list[tuple[float, float, float, float]] = []
    raw_arcs: list[dict[str, Any]] = []
    raw_circles: list[tuple[float, float, float]] = []
    for pts, closed in chains:
        ls, acs, crs = vt._classify_chain(pts, bw_dil, closed=closed)
        raw_lines.extend(ls)
        raw_arcs.extend(acs)
        raw_circles.extend(crs)

    stitched_arcs, stitched_circles = vt._stitch_arcs_and_circles(raw_arcs, raw_circles, bw_dil)
    merged_lines = vt._merge_collinear_ink_verified(raw_lines, valid_mask)
    split_lines = vt._split_lines_on_white(merged_lines, valid_mask, max_white_run=3)
    return vt._l0_prune_dual(split_lines, stitched_arcs, stitched_circles, bw_geo)


def _run_stage2_vectorize(
    gray: np.ndarray,
    tmask: np.ndarray,
    vec_ver: str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, int], str]:
    """Run Stage 2 vectorization (vectorize_v4 preferred, clean fallback to vectorize_tool)."""
    mod_used = "vectorize_tool"
    vec_fn = None
    if vec_ver in ("auto", "v4"):
        m = _try_import("vectorize_v4")
        if m is not None and hasattr(m, "extract_primitives_v4"):
            vec_fn = m.extract_primitives_v4
            mod_used = "vectorize_v4"
        elif vec_ver == "v4":
            raise RuntimeError("Requested --vec-ver v4 but vectorize_v4.extract_primitives_v4 is not available")
    if vec_fn is None:
        vec_fn = _extract_primitives_v3_fallback
        mod_used = "vectorize_tool"

    final_lines, final_arcs, final_circles = vec_fn(gray, tmask)

    prims: list[dict[str, Any]] = []
    for x1, y1, x2, y2 in final_lines:
        p = {
            "id": len(prims),
            "type": "line",
            "x1": round(float(x1), 3),
            "y1": round(float(y1), 3),
            "x2": round(float(x2), 3),
            "y2": round(float(y2), 3),
            "length": round(math.hypot(float(x2) - float(x1), float(y2) - float(y1)), 3),
            "semantic": "",
            "cluster_id": "",
        }
        p["bbox"] = _prim_bbox(p)
        prims.append(p)

    for a in final_arcs:
        p = {
            "id": len(prims),
            "type": "arc",
            "cx": round(float(a["cx"]), 1),
            "cy": round(float(a["cy"]), 1),
            "r": round(float(a["r"]), 1),
            "a0": round(float(a["a0"]), 4),
            "a1": round(float(a["a1"]), 4),
            "span_deg": round(float(a["span_deg"]), 1),
            "large": int(a["large"]),
            "sweep": int(a["sweep"]),
            "sx": round(float(a["sx"]), 1),
            "sy": round(float(a["sy"]), 1),
            "ex": round(float(a["ex"]), 1),
            "ey": round(float(a["ey"]), 1),
            "semantic": "",
            "cluster_id": "",
        }
        p["bbox"] = _prim_bbox(p)
        prims.append(p)

    for cx, cy, r in final_circles:
        p = {
            "id": len(prims),
            "type": "circle",
            "cx": round(float(cx), 1),
            "cy": round(float(cy), 1),
            "r": round(float(r), 1),
            "semantic": "",
            "cluster_id": "",
        }
        p["bbox"] = _prim_bbox(p)
        prims.append(p)

    counts = {"line": len(final_lines), "arc": len(final_arcs), "circle": len(final_circles), "total": len(prims)}
    return prims, counts, mod_used


def _run_stage3_semantics(
    prims: list[dict[str, Any]],
    img_bgr: np.ndarray,
    ocr_texts: list[dict[str, Any]],
    tmask: np.ndarray,
    sem_ver: str = "auto",
    drawing_type: str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], str]:
    """Run Stage 3 offline semantic prediction (semantic_v4 preferred, clean fallback to v3)."""
    H, W = img_bgr.shape[:2]
    mod_used = "semantic_tool"
    sem_mod = None
    if sem_ver in ("auto", "v4"):
        m = _try_import("semantic_v4")
        if m is not None and hasattr(m, "predict_semantics_v4"):
            sem_mod = m
            mod_used = "semantic_v4"
        elif sem_ver == "v4":
            raise RuntimeError("Requested --sem-ver v4 but semantic_v4.predict_semantics_v4 is not available")

    if sem_mod is not None:
        res = sem_mod.predict_semantics_v4(
            prims=prims,
            img_bgr=img_bgr,
            ocr_texts=ocr_texts,
            drawing_type=drawing_type,
            tmask=tmask,
        )
        auto_labels: dict[Any, str] = res.get("auto_labels") or {}
        clusters: list[dict[str, Any]] = res.get("clusters") or []
        geo_meta: dict[str, Any] = res.get("geo_meta") or {}
        audit_packet: dict[str, Any] = res.get("audit_packet") or {}

        # Synchronize cluster_id & authoritative auto_labels onto prims
        prim_by_id = {p["id"]: p for p in prims}
        for p in prims:
            p.setdefault("semantic", "")
            p.setdefault("cluster_id", "")
        for cl in clusters:
            cl_sem = (cl.get("semantic") or "").strip()
            for pid in cl.get("prim_ids", []):
                p = prim_by_id.get(pid)
                if p is not None:
                    p["cluster_id"] = cl["id"]
                    if cl_sem:
                        p["semantic"] = cl_sem
        for raw_pid, sem in auto_labels.items():
            p = prim_by_id.get(int(raw_pid))
            if p is not None:
                p["semantic"] = (sem or "").strip()

        # Prune unlabeled micro-arc noise (unmasked text/rebar/corner artifacts) on drawing types
        # that contain no small rounded sanitary/furniture fixtures!
        dtype_s = str(geo_meta.get("drawing_type") or "")
        subtype_s = str(geo_meta.get("drawing_subtype") or "")
        auto_cnts = geo_meta.get("auto_labeled_counts") or {}
        if dtype_s == "structural" and subtype_s != "structural_hybrid":
            for p in prims:
                if p["type"] == "arc" and float(p.get("r", 0.0)) < 22.0 and not (p.get("semantic") or "").strip():
                    p["deleted"] = True
        elif dtype_s == "architectural" and not any(
            int(auto_cnts.get(k, 0)) > 0 for k in ("toilet", "sink", "urinal", "squat_toilet", "bathtub")
        ):
            for p in prims:
                if p["type"] == "arc" and float(p.get("r", 0.0)) < 12.0 and not (p.get("semantic") or "").strip():
                    p["deleted"] = True

        if not audit_packet:
            audit_packet = build_fallback_audit_packet(prims, clusters, ocr_texts, geo_meta)
        return clusters, geo_meta, audit_packet, mod_used

    # Fallback to v3 clustering + semantic_tool
    import vectorize_tool as vt

    clusters, geo_meta = vt._build_clusters_v3(prims, img_bgr, W, H, ocr_texts)
    audit_packet = build_fallback_audit_packet(prims, clusters, ocr_texts, geo_meta)
    return clusters, geo_meta, audit_packet, "semantic_tool"


def _add_call(summary, call):
    summary.setdefault("call_details", []).append(call)
    summary["num_calls"] += 1
    summary["total_calls"] = summary["num_calls"]
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens"):
        summary["total_" + key] += int(call.get(key, 0))
    summary["input_tokens"] = summary["total_prompt_tokens"]
    summary["output_tokens"] = summary["total_completion_tokens"]
    summary["retries"] += int(call.get("retries", 0))
    summary["errors"] += int(not call.get("ok"))
    summary["json_success_rate"] = round(1 - summary["errors"] / summary["num_calls"], 3)
    costs = (summary["total_cost_usd"], call.get("cost_usd", 0))
    summary["total_cost_usd"] = None if None in costs else round(sum(costs), 6)
    summary["cost_usd"] = summary["total_cost_usd"]
    summary["wall_sec"] = round(summary["wall_sec"] + call.get("latency_sec", 0), 2)


def run_pipeline_v4(
    image_path: Path,
    output_svg: Path,
    *,
    work_dir: Path | None = None,
    use_vlm: bool = True,
    ocr_ver: str = "auto",
    vec_ver: str = "auto",
    sem_ver: str = "auto",
    pass2_mode: str = "auto",
    max_sheets: int = 4,
    thinking_mode: str | None = None,
    vlm_model: str | None = None,
    vlm_base_url: str | None = None,
    render_verify_images: bool = True,
    use_blocks: bool = True,
    route_selector: Callable | None = None,
    fit_lifts: bool = False,
    lift_roles: bool = False,
    vlm_client: VLMClient | None = None,
    lift_role_selector: Callable | None = None,
) -> dict[str, Any]:
    """Run the complete end-to-end PNG2SVG v4 pipeline on one drawing."""
    t_total = time.time()
    img_p = image_path.resolve()
    out_svg = output_svg.resolve()
    if not img_p.is_file():
        return {"ok": False, "error": f"Input image not found: {img_p}"}

    wdir = (work_dir.resolve() if work_dir is not None else (out_svg.parent / "work").resolve())
    wdir.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.imread(str(img_p))
    if img_bgr is None:
        return {"ok": False, "error": f"Failed to read image: {img_p}"}
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    timings: dict[str, float] = {}

    # --- Stage 1: OCR ---
    t0 = time.time()
    texts, tmask, ocr_meta, ocr_mod = _run_stage1_ocr(img_p, wdir, ocr_ver=ocr_ver)
    timings["ocr_sec"] = round(time.time() - t0, 2)

    # --- Stage 2: Vectorization ---
    t0 = time.time()
    prims, prim_counts, vec_mod = _run_stage2_vectorize(gray, tmask, vec_ver=vec_ver)
    timings["vec_sec"] = round(time.time() - t0, 2)

    # Discover candidates before semantics can merge or remove a diagonal.
    fit_lifts = fit_lifts or lift_roles or lift_role_selector is not None
    if fit_lifts:
        from agent_lift import frames
        t0 = time.time()
        lift_frames = frames(gray, prims)
        timings["lift_search_sec"] = round(time.time() - t0, 2)

    # Optional planning boundary. No labels, deletions or local fits exist yet.
    route = "auto"
    if route_selector is not None:
        t0 = time.time()
        route = route_selector(gray, texts, prims, tmask)
        timings["route_sec"] = round(time.time() - t0, 2)

    # --- Stage 3: Offline Semantics ---
    t0 = time.time()
    clusters, geo_meta, audit_packet, sem_mod = _run_stage3_semantics(
        prims, img_bgr, texts, tmask, sem_ver=sem_ver, drawing_type=route,
    )
    timings["sem_sec"] = round(time.time() - t0, 2)

    # Persist offline state + initial semantic preview + draft.svg
    (wdir / "primitives.json").write_text(
        json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "primitives": prims}, ensure_ascii=False),
        encoding="utf-8",
    )
    (wdir / "clusters.json").write_text(
        json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "clusters": clusters}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (wdir / "audit_packet.json").write_text(
        json.dumps(audit_packet, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    emit_svg_v4(W, H, prims, texts, wdir / "draft.svg")
    init_sem_counts = render_semantic_overview(gray, prims, wdir / "init_semantics.png")

    # --- Stage 4: Fixed-Budget Parallel VLM Auditor ---
    vlm_telemetry: dict[str, Any] | None = None
    vlm_edit_stats: dict[str, Any] | None = None
    vlm_error: str | None = None
    vlm_cfg = None

    if use_vlm:
        # Save pre-VLM snapshot for debugging / clean ablation
        (wdir / "pre_vlm_primitives.json").write_text(
            json.dumps({"width": W, "height": H, "primitives": prims}, ensure_ascii=False),
            encoding="utf-8",
        )
        t0 = time.time()
        try:
            vlm_cfg = vlm_client.config if vlm_client is not None else resolve_vlm_config(
                model_override=vlm_model,
                base_url_override=vlm_base_url,
                max_sheets=max_sheets,
                thinking_mode=thinking_mode,
            )
            # Match ocr_review.png cells to exact items if ocr_v4 provided review_items
            rev_items: list[dict[str, Any]] | None = None
            if isinstance(ocr_meta.get("review_items"), list) and ocr_meta["review_items"]:
                if isinstance(ocr_meta["review_items"][0], dict):
                    rev_items = ocr_meta["review_items"]
                else:
                    id_set = list(ocr_meta["review_items"])
                    t_by_id = {t["id"]: t for t in texts}
                    rev_items = [t_by_id[tid] for tid in id_set if tid in t_by_id]
            elif isinstance(ocr_meta.get("low_confidence_sample"), list) and ocr_meta["low_confidence_sample"]:
                rev_items = ocr_meta["low_confidence_sample"]

            audit_res = run_vlm_audit(
                work_dir=wdir,
                gray=gray,
                tmask=tmask,
                prims=prims,
                clusters=clusters,
                texts=texts,
                geo_meta=geo_meta,
                audit_packet=audit_packet,
                ocr_review_path=wdir / "ocr_review.png",
                ocr_review_items=rev_items,
                config=vlm_cfg,
                client=vlm_client,
            )
            vlm_telemetry = audit_res.get("telemetry")
            edits = audit_res.get("edits") or {}
            vlm_edit_stats = apply_edits(
                prims,
                clusters,
                texts,
                drop_classes=edits.get("drop_classes"),
                reclassify_classes=edits.get("reclassify_classes"),
                cluster_labels=edits.get("cluster_labels"),
                prim_labels=edits.get("prim_labels"),
                box_labels=edits.get("box_labels"),
                text_edits=edits.get("text_edits"),
            )
            vlm_edit_stats["decisions_log"] = edits.get("decisions_log", [])
        except Exception as e:
            vlm_error = f"{type(e).__name__}: {e}"
        timings["vlm_pass1_sec"] = round(time.time() - t0, 2)

    # --- Stage 4b: P1-B Semantic-Guided 3x Local ROI Re-Vectorization ---
    # Strictly inside localized compact fixture/furniture boxes (< 4% canvas area): recovers narrow
    # parallel inner rims (valley-verified at 3x) & r=1.8..14px rounded corner fillets pre-labeled!
    t0 = time.time()
    try:
        from revec_local import refine_fixture_rois_3x

        revec3x_stats = refine_fixture_rois_3x(gray, tmask, prims)
    except Exception:
        revec3x_stats = {"rois": 0, "arcs_added": 0, "lines_added": 0, "chords_replaced": 0}
    timings["revec3x_sec"] = round(time.time() - t0, 2)

    block_stats = None
    snapshot = wdir / "block_candidates.json"
    snapshot.unlink(missing_ok=True)
    (wdir / "block_review.png").unlink(missing_ok=True)
    if use_blocks and sem_mod == "semantic_v4":
        t0 = time.time()
        try:
            from cad_review import reconstruct
            client = None
            if vlm_cfg and vlm_telemetry and not vlm_error:
                client = vlm_client if vlm_client is not None else VLMClient(vlm_cfg)
            block_stats, block_tel = reconstruct(gray, prims, geo_meta, texts, wdir, client, tmask=tmask)
            if block_tel and vlm_telemetry:
                _add_call(vlm_telemetry, block_tel)
        except Exception as exc:
            block_stats = {"error": f"{type(exc).__name__}: {exc}"}
        timings["block_sec"] = round(time.time() - t0, 2)

    # Persist post-Pass-1 state
    (wdir / "primitives.json").write_text(
        json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "primitives": prims}, ensure_ascii=False),
        encoding="utf-8",
    )
    (wdir / "clusters.json").write_text(
        json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "clusters": clusters}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ocr_data = json.loads((wdir / "ocr_texts.json").read_text(encoding="utf-8")) if (wdir / "ocr_texts.json").is_file() else {"width": W, "height": H}
    ocr_data["texts"] = texts
    (wdir / "ocr_texts.json").write_text(json.dumps(ocr_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Stage 5: Compile + Deterministic Verify (+ Optional Pass 2) ---
    t0 = time.time()
    def compile_current():
        counts = emit_svg_v4(W, H, prims, texts, out_svg)
        verification = verify_svg_v4(
            out_svg, gray, wdir, prims=prims, tmask=tmask,
            render_images=render_verify_images or (use_vlm and pass2_mode != "never"),
        )
        return counts, verification

    try:
        elem_counts, verify_res = compile_current()
        if snapshot.is_file() and not verify_res["strict_valid"]:
            raise ValueError("Candidate SVG failed strict verification")
    except (ValueError, TypeError, ArithmeticError, cv2.error) as exc:
        if not snapshot.is_file():
            raise
        prims[:] = json.loads(snapshot.read_text(encoding="utf-8"))["before"]
        snapshot.unlink()
        block_stats = {"applied": {}, "rollback": str(exc)}
        (wdir / "primitives.json").write_text(
            json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "primitives": prims}, ensure_ascii=False),
            encoding="utf-8",
        )
        elem_counts, verify_res = compile_current()
    timings["compile_verify_sec"] = round(time.time() - t0, 2)

    pass2_info: dict[str, Any] | None = None
    if use_vlm and vlm_error is None and vlm_cfg is not None and should_trigger_pass2(verify_res, pass2_mode=pass2_mode):
        t0 = time.time()
        try:
            p2 = run_vlm_pass2_check(
                work_dir=wdir,
                verify_res=verify_res,
                audit_packet=audit_packet,
                config=vlm_cfg,
                client=vlm_client,
            )
            p2_edits = p2.get("edits") or {}
            if p2_edits.get("drop_classes") or p2_edits.get("reclassify_classes"):
                p2_stats = apply_edits(
                    prims,
                    clusters,
                    texts,
                    drop_classes=p2_edits.get("drop_classes"),
                    reclassify_classes=p2_edits.get("reclassify_classes"),
                )
                (wdir / "primitives.json").write_text(
                    json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "primitives": prims}, ensure_ascii=False),
                    encoding="utf-8",
                )
                (wdir / "clusters.json").write_text(
                    json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "clusters": clusters}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                elem_counts = emit_svg_v4(W, H, prims, texts, out_svg)
                verify_res = verify_svg_v4(out_svg, gray, wdir, prims=prims, tmask=tmask, render_images=render_verify_images)
                pass2_info = {"applied": True, "stats": p2_stats, "telemetry": p2.get("telemetry")}
            else:
                pass2_info = {"applied": False, "telemetry": p2.get("telemetry")}

            # Fold Pass 2 cost/tokens into overall vlm_telemetry
            if vlm_telemetry and isinstance(p2.get("telemetry"), dict) and "cost_usd" in p2["telemetry"]:
                _add_call(vlm_telemetry, p2["telemetry"])
        except Exception as e:
            pass2_info = {"applied": False, "error": f"{type(e).__name__}: {e}"}
        timings["vlm_pass2_sec"] = round(time.time() - t0, 2)

    lift_stats = None
    if fit_lifts:
        from agent_lift import assemblies, confirmed
        from cad_blocks import apply

        t0 = time.time()
        props = confirmed(prims, assemblies(gray, prims, lift_frames))
        if lift_role_selector is not None:
            props = lift_role_selector(gray, prims, props)
        elif lift_roles:
            from agent_ownership import refine_lifts
            props = refine_lifts(gray.shape, prims, props)
        lift_stats = {"frames": len(lift_frames), "applied": {}, "rollback": False}
        if props:
            previous = prims[:]
            prims[:] = [dict(p) for p in previous]
            changed = apply(prims, props)
            try:
                counts, candidate = compile_current()
                if (changed.get("conflicts") or not candidate["strict_valid"] or
                        candidate["rendered_geo_4px"]["f1"] + 0.05 < verify_res["rendered_geo_4px"]["f1"]):
                    raise ValueError("Lift candidate failed verification")
            except (ValueError, TypeError, ArithmeticError, cv2.error) as exc:
                prims[:] = previous
                lift_stats.update(rollback=True, reason=str(exc))
                elem_counts, verify_res = compile_current()
            else:
                elem_counts, verify_res = counts, candidate
                lift_stats["applied"] = changed
                (wdir / "primitives.json").write_text(
                    json.dumps({"width": W, "height": H, "geo_meta": geo_meta, "primitives": prims}, ensure_ascii=False),
                    encoding="utf-8",
                )
        timings["lift_fit_sec"] = round(time.time() - t0, 2)

    timings["total_sec"] = round(time.time() - t_total, 2)

    # Compact preview of remaining unlabeled compact clusters (helpful for optional refinement)
    remaining_unlabeled = []
    for c in clusters:
        if not (c.get("semantic") or "").strip() and c["id"].startswith("C") and c["id"][1:].isdigit():
            remaining_unlabeled.append(
                {
                    "id": c["id"],
                    "count": c.get("count", len(c.get("prim_ids", []))),
                    "types": c.get("types", {}),
                    "bbox": c["bbox"],
                    "near_texts": (c.get("near_texts") or [])[:3],
                    **({"ai_hints": c["ai_hints"]} if c.get("ai_hints") else {}),
                }
            )
    remaining_unlabeled.sort(key=lambda x: -x["count"])

    summary: dict[str, Any] = {
        "ok": True,
        "image_path": str(img_p),
        "output_svg": str(out_svg),
        "svg_bytes": out_svg.stat().st_size if out_svg.is_file() else 0,
        "work_dir": str(wdir),
        "canvas": [W, H],
        "modules": {"ocr": ocr_mod, "vec": vec_mod, "sem": sem_mod, "vlm_enabled": bool(use_vlm)},
        "drawing_type": geo_meta.get("drawing_type"),
        "drawing_subtype": geo_meta.get("drawing_subtype"),
        "timings": timings,
        "ocr_stats": {"total_texts": len(texts), "used_cuda": ocr_meta.get("used_cuda")},
        "primitive_counts": prim_counts,
        "element_counts": elem_counts,
        "init_semantic_counts": init_sem_counts,
        "vlm_edit_stats": vlm_edit_stats,
        "fixture_stats": revec3x_stats,
        "block_stats": block_stats,
        "vlm_telemetry": vlm_telemetry,
        "cost_usd": (vlm_telemetry or {}).get("cost_usd", 0.0),
        "vlm_error": vlm_error,
        "pass2": pass2_info,
        "verification": verify_res,
        "remaining_unlabeled_clusters": remaining_unlabeled[:20],
    }

    if lift_stats is not None:
        summary["lift_stats"] = lift_stats
    (wdir / "pipeline_v4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="PNG2SVG v4 Hybrid Offline + Parallel VLM Pipeline")
    ap.add_argument("image", type=Path, help="Input drawing PNG path")
    ap.add_argument("output_svg", type=Path, help="Output competition SVG path")
    vlm_grp = ap.add_mutually_exclusive_group()
    vlm_grp.add_argument("--vlm", dest="use_vlm", action="store_true", help="Enable parallel VLM auditor (default)")
    vlm_grp.add_argument("--no-vlm", dest="use_vlm", action="store_false", help="Pure offline deterministic mode")
    ap.set_defaults(use_vlm=True)
    ap.add_argument("--work-dir", type=Path, default=None, help="Directory for intermediate artifacts")
    ap.add_argument("--ocr-ver", choices=("auto", "v4", "v3"), default="auto")
    ap.add_argument("--vec-ver", choices=("auto", "v4", "v3"), default="auto")
    ap.add_argument("--sem-ver", choices=("auto", "v4", "v3"), default="auto")
    ap.add_argument("--pass2", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--max-sheets", type=int, default=4, help="Max contact sheets for parallel VLM audit (default 4)")
    ap.add_argument("--thinking", choices=("auto", "off"), default=None, help="VLM thinking mode")
    ap.add_argument("--vlm-model", type=str, default=None, help="Override VLM model ID")
    ap.add_argument("--vlm-base-url", type=str, default=None, help="Override OpenAI-compatible base URL")
    ap.add_argument("--no-blocks", action="store_true", help="Disable v6 reconstruction for ablation")
    ap.add_argument("--fit-lifts", action="store_true", help="Fit corroborated lift parts and verify the result")
    ap.add_argument("--lift-roles", action="store_true", help="Also reassign nearby misclassified strokes by geometry (implies --fit-lifts)")
    ap.add_argument("--no-verify-images", action="store_true", help="Skip saving verify_semantics/hotspots PNGs (faster batch offline)")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional path to write full summary JSON")
    args = ap.parse_args()

    res = run_pipeline_v4(
        image_path=args.image,
        output_svg=args.output_svg,
        work_dir=args.work_dir,
        use_vlm=args.use_vlm,
        ocr_ver=args.ocr_ver,
        vec_ver=args.vec_ver,
        sem_ver=args.sem_ver,
        pass2_mode=args.pass2,
        max_sheets=args.max_sheets,
        thinking_mode=args.thinking,
        vlm_model=args.vlm_model,
        vlm_base_url=args.vlm_base_url,
        render_verify_images=not args.no_verify_images,
        use_blocks=not args.no_blocks,
        fit_lifts=args.fit_lifts,
        lift_roles=args.lift_roles,
    )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact final JSON line on stdout for downstream harnesses
    compact = {
        "ok": res.get("ok"),
        "error": res.get("error"),
        "output_svg": res.get("output_svg"),
        "svg_bytes": res.get("svg_bytes"),
        "modules": res.get("modules"),
        "drawing_type": res.get("drawing_type"),
        "drawing_subtype": res.get("drawing_subtype"),
        "timings": res.get("timings"),
        "strict_valid": (res.get("verification") or {}).get("strict_valid"),
        "rendered_geo_4px": (res.get("verification") or {}).get("rendered_geo_4px"),
        "target_classes_used": (res.get("verification") or {}).get("target_classes_used"),
        "vlm_cost_usd": (res.get("vlm_telemetry") or {}).get("total_cost_usd"),
        "vlm_wall_sec": (res.get("vlm_telemetry") or {}).get("wall_sec"),
        "vlm_error": res.get("vlm_error"),
    }
    print(json.dumps(compact, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
