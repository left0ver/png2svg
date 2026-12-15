"""CLI operations on persisted candidates. Never accept model-generated geometry here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from cad_blocks import apply
from cad_review import digest, preview, restore
from svg_compiler_v4 import emit_svg_v4, verify_svg_v4

STRUCTURE = {
    "shaft_end",
    "slot",
    "joist",
    "steel_panel",
    "curved_void",
    "bay",
    "node",
    "post",
    "hanger",
    "rail",
    "stroke",
    "tie_tip",
}
TOOLS = {
    "cad_find_repeated_blocks",
    "cad_compare_candidates",
    "cad_fit_fixture",
    "cad_resolve_structure",
    "cad_revectorize_region",
    "cad_propagate_instance",
}


def local_path(cwd, name, suffix):
    path = (cwd / name).resolve()
    if not path.is_relative_to(cwd) or path.suffix.lower() != suffix:
        raise ValueError("Expected workspace-local " + suffix + " path")
    return path


def selection(state, props, tool, args):
    """Filter stored candidates by kind and center. Instance numbers are snapshot-local."""
    family = args.get("family")
    region = args.get("region")
    seed = args.get("instance")
    if seed is not None:
        if type(seed) is not int or not 0 <= seed < len(props):
            raise ValueError("Invalid candidate index")
        if family and family != props[seed].kind:
            raise ValueError("Instance does not belong to that family")
        family = props[seed].kind
    if family is not None and family not in state["groups"]:
        raise ValueError("Unknown family")
    if tool == "cad_propagate_instance" and seed is None:
        raise ValueError("Provide an instance to propagate")
    if tool == "cad_revectorize_region" and region is None:
        raise ValueError("Provide a region")
    if tool in {"cad_fit_fixture", "cad_resolve_structure"} and not family:
        raise ValueError("Choose a family")
    if region is not None and (
        len(region) != 4 or region[0] >= region[2] or region[1] >= region[3]
    ):
        raise ValueError("Invalid region")
    found = {}
    for i, p in enumerate(props):
        if family and family != p.kind:
            continue
        if seed is not None and tool != "cad_propagate_instance" and seed != i:
            continue
        if tool == "cad_fit_fixture" and p.kind in STRUCTURE:
            continue
        if tool == "cad_resolve_structure" and p.kind not in STRUCTURE:
            continue
        if tool == "cad_revectorize_region" and not p.add:
            continue
        if tool == "cad_find_repeated_blocks" and len(state["groups"][p.kind]) < 2:
            continue
        x, y, u, v = p.box
        if region and not (
            region[0] <= (x + u) / 2 <= region[2]
            and region[1] <= (y + v) / 2 <= region[3]
        ):
            continue
        found.setdefault(p.kind, []).append(i)
    return found


def run_tool(tool, cwd, args):
    work = cwd / "work"
    cache = work / "block_candidates.json"
    if not cache.is_file():
        return {"ok": False, "error": "No stored candidates for this drawing"}
    state = json.loads(cache.read_text())
    props = restore(state)
    found = selection(state, props, tool, args)
    if not found:
        return {"ok": False, "error": "No matching candidates"}
    prim_file = work / "primitives.json"
    data = json.loads(prim_file.read_text())
    if digest(data["primitives"]) != state["after_hash"]:
        return {
            "ok": False,
            "error": "Drawing changed after reconstruction. Preserving subsequent edits.",
        }
    enabled = set(
        state.get("enabled", [i for k in state["selected"] for i in state["groups"][k]])
    )
    info = [
        {
            "family": k,
            "instances": len(ids),
            "active": len(enabled.intersection(ids)),
            "examples": [
                {"instance": i, "bbox": [round(a, 1) for a in props[i].box]}
                for i in ids[:3]
            ],
        }
        for k, ids in found.items()
    ]
    if tool == "cad_find_repeated_blocks":
        return {"ok": True, "groups": info}
    image = local_path(cwd, args.get("image_path", "input/drawing.png"), ".png")
    source = cv2.imread(str(image))
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY) if source is not None else None
    if gray is None or gray.shape != (data["height"], data["width"]):
        return {"ok": False, "error": "Missing or mismatched source image"}
    if (
        state.get("source_hash")
        and hashlib.sha256(gray.tobytes()).hexdigest() != state["source_hash"]
    ):
        return {"ok": False, "error": "Source changed after reconstruction"}
    texts = json.loads((work / "ocr_texts.json").read_text())["texts"]
    if tool == "cad_compare_candidates":
        sheet = work / "candidate_preview.png"
        subset = dict(list(found.items())[:6])
        rows = preview(gray, state["before"], props, subset, sheet, texts)
        return {
            "ok": True,
            "groups": info,
            "rows": rows,
            "image_path": "work/" + sheet.name,
        }
    if args.get("choice") not in ("A", "B"):
        raise ValueError("Choose A or B")
    targets = {i for ids in found.values() for i in ids}
    if args["choice"] == "B":
        enabled.update(targets)
    else:
        enabled.difference_update(targets)
    out = local_path(cwd, args["output_svg"], ".svg")
    edited = [p.copy() for p in state["before"]]
    applied = apply(edited, [p for i, p in enumerate(props) if i in enabled])
    with TemporaryDirectory(dir=work) as temp:
        stage = Path(temp)
        old = stage / "original.svg"
        trial = stage / "candidate.svg"

        def compile_and_check(path, prims):
            emit_svg_v4(data["width"], data["height"], prims, texts, path)
            return verify_svg_v4(path, gray, stage, prims=prims, render_images=False)

        baseline = compile_and_check(old, data["primitives"])
        if not out.is_file() or old.read_bytes() != out.read_bytes():
            return {
                "ok": False,
                "error": "Output missing or externally edited. Supply the original SVG path.",
            }
        ver = compile_and_check(trial, edited)
        if (
            not ver["strict_valid"]
            or ver["rendered_geo_4px"]["f1"] + 0.05 < baseline["rendered_geo_4px"]["f1"]
        ):
            return {
                "ok": False,
                "error": "Rejected by SVG or render verification",
                "verification": ver,
            }
        data["primitives"] = edited
        state["enabled"] = sorted(enabled)
        state["after_hash"] = digest(edited)
        # Stage all changes before touching the current validated drawing.
        for path, obj in ((prim_file, data), (cache, state)):
            (stage / path.name).write_text(
                json.dumps(obj, ensure_ascii=False), encoding="utf-8"
            )
        (stage / prim_file.name).replace(prim_file)
        (stage / cache.name).replace(cache)
        trial.replace(out)
    return {
        "ok": True,
        "output_svg": str(out.relative_to(cwd)),
        "requested": len(targets),
        "applied": applied,
        "verification": {
            "strict_valid": True,
            "rendered_geo_4px": ver["rendered_geo_4px"],
        },
    }
