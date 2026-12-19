"""Transactional drawing revisions and the restricted tools available to the planner."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cad_review
import cv2
import numpy as np
from agent_regions import (
    BACKGROUND,
    FOCUS,
    cell_box,
    crop_preview,
    gap_cells,
    inside,
    mark_cells,
    region_labels,
    summary,
)
from agent_symbols import find_families, symbol_edits, symbol_sheet
from cad_blocks import apply
from pipeline_v4 import _run_stage3_semantics
from revec_local import refine_fixture_rois_3x
from svg_compiler_v4 import (
    emit_svg_v4,
    render_cluster_contact_sheets,
    render_original_with_grid,
    render_semantic_overview,
    verify_svg_v4,
)


@dataclass
class Revision:
    prims: list
    meta: dict
    check: dict
    svg: Path
    base_dir: Path
    enabled: set = field(default_factory=set)

    def describe(self):
        return {
            "solver": self.meta["drawing_subtype"],
            "ink_F1_4px": self.check["rendered_geo_4px"]["f1"],
            "labels": summary(self.prims),
            "added_fits": sorted(self.enabled),
        }


def safe_check(check, original):
    # Ink agreement is a geometric veto, NOT a semantic reward.
    return (
        check["strict_valid"]
        and check["rendered_geo_4px"]["f1"] + 0.05 >= original["rendered_geo_4px"]["f1"]
    )


def fit_sheet(rev, gray, texts, output):
    snapshot = rev.base_dir / "block_candidates.json"
    if not snapshot.is_file():
        return [], {}
    state = json.loads(snapshot.read_text())
    groups = {
        k: v
        for k, v in state["groups"].items()
        if k not in state["selected"] and k not in rev.enabled
    }
    if not groups:
        return [], {}
    props = cad_review.restore(state)
    # Avoid applying a stale proposal over a changed or retired stroke.
    available = {}
    for kind, indices in groups.items():
        valid = [
            i
            for i in indices
            if all(
                not rev.prims[j].get("deleted")
                and rev.prims[j]["semantic"] == state["before"][j]["semantic"]
                for j in set(props[i].remove) | set(props[i].labels)
            )
        ]
        if valid:
            available[kind] = valid
    groups = available
    rows = cad_review.preview(gray, rev.prims, props, groups, output, texts)
    return rows, {k: [props[i] for i in ids] for k, ids in groups.items()}


def inspect_groups(prims, box, prefix):
    """Group unidentified strokes at native resolution inside a NEW model-selected ROI."""
    x, y, r, b = box
    from svg_compiler_v4 import draw_prim

    canvas = np.zeros((b - y + 1, r - x + 1), np.uint8)
    pool = [
        p
        for p in prims
        if not p.get("deleted") and p["semantic"] in BACKGROUND and inside(box, p)
    ]
    for p in pool:
        draw_prim(canvas, p, x, y, 1.0, (255, 255, 255), 3)
    _, lab = cv2.connectedComponents(canvas)
    groups = {}
    for p in pool:
        if p["type"] == "line":
            a, c = p["x1"], p["y1"]
        elif p["type"] == "circle":
            a, c = p["cx"] + p["r"], p["cy"]
        else:
            a, c = p["sx"], p["sy"]
        i, j = round(c - y), round(a - x)
        if not (0 <= i < lab.shape[0] and 0 <= j < lab.shape[1]) or not lab[i, j]:
            continue
        groups.setdefault(int(lab[i, j]), []).append(p)
    out = {}
    for group in sorted(groups.values(), key=len, reverse=True):
        if not 2 <= len(group) <= 90:
            continue
        coords = np.array([p["bbox"] for p in group])
        bounds = [*coords[:, :2].min(0), *coords[:, 2:].max(0)]
        if max(bounds[2] - bounds[0], bounds[3] - bounds[1]) > 420:
            continue
        key = f"{prefix}G{len(out) + 1}"
        out[key] = {
            "id": key,
            "bbox": bounds,
            "prim_ids": [p["id"] for p in group],
            "types": dict(Counter(p["type"] for p in group)),
        }
        if len(out) == 6:
            break
    return out


class Workspace:
    def __init__(self, root, gray, texts, raw, mask, initial):
        self.root, self.gray, self.texts, self.raw, self.mask = (
            root,
            gray,
            texts,
            raw,
            mask,
        )
        self.versions = {"A": initial}
        self.current = "A"
        self.groups = {}
        self.candidates = {}
        self.symbols = {}
        self.shown_symbols = set()
        self.records = []
        self.feedback = []
        self.regional_calls = 0
        self.alternative_tried = False

    def compare_routes(self):
        """Surface a real independently verified alternative on a routing conflict."""
        rev = self.versions["A"]
        if (
            self.alternative_tried
            or rev.meta.get("automatic_subtype", rev.meta["drawing_subtype"])
            == rev.meta["drawing_subtype"]
        ):
            return
        before = self.current
        self.execute("alternate", {"actions": [{"tool": "alternate"}]})
        self.current = before
        self.records[-1]["active"] = before

    def verify(self, prims, path):
        h, w = self.gray.shape
        emit_svg_v4(w, h, prims, self.texts, path)
        return verify_svg_v4(
            path,
            self.gray,
            self.root,
            prims=prims,
            tmask=self.mask,
            render_images=False,
        )

    def alternate(self):
        """Rerun from the pristine vectorizer output, never a partially edited SVG."""
        orig = self.versions["A"]
        route = orig.meta.get("automatic_subtype", orig.meta["drawing_subtype"])
        if route == orig.meta["drawing_subtype"] or self.alternative_tried:
            raise ValueError("No other untried global solver")
        self.alternative_tried = True
        folder = self.root / "alternative"
        folder.mkdir(exist_ok=True)
        prims = [p.copy() for p in self.raw]
        _, meta, _, _ = _run_stage3_semantics(
            prims,
            cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR),
            self.texts,
            self.mask,
            sem_ver="v4",
            drawing_type=route,
        )
        refine_fixture_rois_3x(self.gray, self.mask, prims)
        cad_review.reconstruct(
            self.gray, prims, meta, self.texts, folder, tmask=self.mask
        )
        return prims, meta, folder

    def observe(self, tag, include_fits):
        current = self.versions[self.current]
        overlay = self.root / f"{tag}_map.png"
        render_semantic_overview(self.gray, current.prims, overlay, 1350, 920)
        source = self.root / "cells.png"
        height, width = self.gray.shape
        scaled_h = round(height * min(1350 / width, 920 / height, 1.0))
        if not source.exists():
            render_original_with_grid(self.gray, source, 1350, 920)
            mark_cells(source, scaled_h)
        mark_cells(overlay, scaled_h)
        info = {
            "canvas_px": list(self.gray.shape[::-1]),
            "cells_with_unclassified_strokes": gap_cells(
                current.prims, self.gray.shape
            ),
            "rescans_left": 5 - self.regional_calls,
            "active": self.current,
            "state": current.describe(),
            "keyword_counts": current.meta["keyword_counts"],
        }
        images = [source, overlay]
        if include_fits:
            info["prior_versions"] = {
                k: v.describe() for k, v in self.versions.items() if k != self.current
            }
            info["last_result"] = self.records[-1] if self.records else {}
            info["zoom_groups"] = list(self.groups)
            if "alternate" in self.versions and tag == "C1":
                comparison = self.root / "other_solver.png"
                other = self.versions["alternate"]
                render_semantic_overview(self.gray, other.prims, comparison, 1350, 920)
                mark_cells(comparison, scaled_h)
                images.append(comparison)
                info["solver_conflict"] = {
                    "third_image": "alternate",
                    "solver": other.meta["drawing_subtype"],
                    "choose": "Compare the second and third images and name the better version in base.",
                }
            images.extend(self.feedback)
            sheet = self.root / f"{tag}_choices.png"
            choices, self.candidates = fit_sheet(current, self.gray, self.texts, sheet)
            if choices:
                info["available_fits"] = choices
                images.append(sheet)
            self.symbols = {}
            if current.meta["drawing_type"] == "architectural" and tag in ("C1", "C2"):
                families = find_families(current.prims, self.gray.shape)
                path = self.root / f"{tag}_symbols.png"
                unseen = [
                    group
                    for group in families
                    if tuple(group[0].ids) not in self.shown_symbols
                ]
                self.symbols = symbol_sheet(
                    self.gray, current.prims, unseen, path, prefix=tag
                )
                if self.symbols:
                    self.shown_symbols.update(
                        tuple(g[0].ids) for g in unseen[: len(self.symbols)]
                    )
                    info["symbols"] = {
                        k: {"labels": v["labels"], "instances": v["instances"]}
                        for k, v in self.symbols.items()
                    }
                    images.append(path)
        return info, images

    def execute(self, tag, decision, *, regional=False):
        """Run one validated tool batch on a copy. Publish only a verified revision."""
        base = self.current if regional else decision.get("base", self.current)
        if not isinstance(base, str) or base not in self.versions:
            base = self.current
            decision = {"actions": []}
        parent = self.versions[base]
        prims, meta, folder = (
            [p.copy() for p in parent.prims],
            parent.meta,
            parent.base_dir,
        )
        enabled = set(parent.enabled)
        previous_groups, self.groups = self.groups, {}
        previous_symbols, self.symbols = self.symbols, {}
        self.feedback = []
        results, crops = [], []
        actions = decision.get("actions", [])
        if not isinstance(actions, list):
            actions = []
        limit = 4
        touched = set()
        for n, action in enumerate(actions[:limit]):
            if not isinstance(action, dict):
                continue
            tool = action.get("tool")
            outcome = {"tool": tool, "status": "rejected"}
            results.append(outcome)
            try:
                if not isinstance(tool, str):
                    raise TypeError("Expected a named tool")
                if regional and tool not in {"extend", "rescan", "stairs", "parking"}:
                    raise ValueError("Not a regional tool")
                if tool == "alternate":
                    if len(actions) != 1:
                        raise ValueError("Run alternate alone")
                    prims, meta, folder = self.alternate()
                    enabled.clear()
                    outcome.update(status="computed", route=meta["drawing_subtype"])
                    continue
                if tool == "fit":
                    family = action.get("family")
                    if (
                        base != self.current
                        or not isinstance(family, str)
                        or family not in self.candidates
                        or family in enabled
                    ):
                        raise ValueError("Fit must be shown for the active revision")
                    proposed = self.candidates[family]
                    writes = {
                        j for p in proposed for j in set(p.remove) | set(p.labels)
                    }
                    if writes & touched:
                        raise ValueError("An earlier change overlaps this fit")
                    stats = apply(prims, proposed)
                    touched.update(writes)
                    if family in stats:
                        enabled.add(family)
                    outcome.update(status="computed", stats=stats)
                    continue
                if tool == "symbols":
                    if base != self.current:
                        raise ValueError("Only change families on the active version")
                    changes = symbol_edits(action, prims, previous_symbols)
                    key = action["family"]
                    symbol = previous_symbols.pop(key)
                    box = symbol["boxes"][0]
                    outcome.update(family=key, instances=symbol["instances"])
                elif tool == "label":
                    group, label = action.get("group"), action.get("label")
                    if (
                        base != self.current
                        or not isinstance(group, str)
                        or group not in previous_groups
                        or not isinstance(label, str)
                        or label not in FOCUS
                    ):
                        raise ValueError(
                            "Only highlighted groups on the active revision are editable"
                        )
                    node = previous_groups.pop(group)
                    box = tuple(round(c) for c in node["bbox"])
                    if (
                        label not in summary(prims)
                        and action.get("confidence") != "high"
                    ):
                        raise ValueError("New class requires high visual confidence")
                    changes = {
                        i: label
                        for i in node["prim_ids"]
                        if not prims[i].get("deleted")
                        and prims[i]["semantic"] in BACKGROUND
                    }
                else:
                    box = cell_box(action.get("cells"), self.gray.shape)
                    outcome["cells"] = action["cells"]
                    if tool == "inspect":
                        if self.groups:
                            raise ValueError("One zoom per round")
                        self.groups = inspect_groups(prims, box, tag)
                        outcome.update(
                            status="inspected", box=box, groups=list(self.groups)
                        )
                        crops.append(crop_preview(self.gray, box, [], f"Zoom {box}"))
                        continue
                    if tool == "rescan":
                        if self.regional_calls >= 5:
                            raise ValueError("Regional solver budget used up")
                        self.regional_calls += 1
                    changes = region_labels(
                        action,
                        self.gray,
                        self.mask,
                        self.texts,
                        prims,
                        meta,
                        box,
                        self.raw,
                    )
                if touched.intersection(changes):
                    raise ValueError("An earlier tool changed these strokes")
                touched.update(changes)
                for idx, sem in changes.items():
                    prims[idx]["semantic"] = sem
                counts = dict(Counter(changes.values()))
                outcome.update(status="computed", box=box, edits=counts)
                crops.append(
                    crop_preview(
                        self.gray,
                        box,
                        [prims[i] for i in changes if inside(box, prims[i])],
                        f"{tag}.{n + 1} {tool} {box} {counts}",
                    )
                )
            except (
                ValueError,
                RuntimeError,
                ArithmeticError,
                IndexError,
                KeyError,
                TypeError,
                cv2.error,
            ) as exc:
                outcome["reason"] = (
                    str(exc)[:120]
                    if isinstance(exc, ValueError)
                    else type(exc).__name__
                )
        record = {"step": tag, "base": base, "tools": results}
        if prims != parent.prims or meta != parent.meta:
            path = self.root / f"{tag}.svg"
            try:
                check = self.verify(prims, path)
                if not safe_check(check, self.versions["A"].check):
                    raise ValueError("Rejected by SVG or ink verification")
                rev = Revision(prims, meta, check, path, folder, enabled)
                self.versions[tag] = rev
                self.current = tag
                record["verified"] = True
            except (ValueError, TypeError, ArithmeticError, cv2.error) as exc:
                record.update(verified=False, rollback=type(exc).__name__)
                self.current = base
                self.groups = {}
                crops.clear()
                path.unlink(missing_ok=True)
        else:
            self.current = base
        if crops:
            path = self.root / f"{tag}_regions.png"
            if cv2.imwrite(str(path), np.vstack(crops)):
                self.feedback.append(path)
        if self.groups:
            sheets = render_cluster_contact_sheets(
                self.gray,
                self.versions[self.current].prims,
                list(self.groups.values()),
                self.root / tag,
            )
            self.feedback.extend(Path(s["image_path"]) for s in sheets)
        record["active"] = self.current
        self.records.append(record)
