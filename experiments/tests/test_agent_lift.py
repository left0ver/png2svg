"""Synthetic, reference-free regression cases for crossed-frame reconstruction."""

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP / "png2svg_kit"), str(EXP / "scripts")]
from agent_lift import (
    Frame,
    _aligned,
    _match,
    assemblies,
    basis,
    cabin,
    confirmed,
    counterboxes,
    frames,
    parse_plan,
    pick,
    rectangle,
)
from agent_ownership import (
    geometric_role,
    read_roles,
    refine_lifts,
    residuals,
    transfer,
)
from agent_planner import ReplayMismatch
from bench_agent_all_tools import all_tools
from bench_agent_lift import check_replay, request
from cad_blocks import apply, line
from run_local_drawings import manifest
from svg_compiler_v4 import _prim_bbox, emit_svg_v4, verify_svg_v4


def drawing(rotation=0, *, weight=True, single=False, filled=False, label="elevator"):
    f = Frame(np.array([165.0, 140.0]), basis(math.radians(rotation)), 72, 84, 1.0)
    raw = cabin(f, label)
    if single:
        raw.pop()
    if weight:
        raw.extend(rectangle(f, (44, -24, 59, 24), "wall"))
    for y in (-95, 95):
        raw.append(line(*f.global_points([(-110, y), (110, y)]), "grid"))
    canvas = np.full((280 * 6, 330 * 6), 255, np.uint8)
    for p in raw:
        a, b = np.rint(
            np.asarray([[p["x1"], p["y1"]], [p["x2"], p["y2"]]]) * 6 + 2.5
        ).astype(int)
        cv2.line(canvas, tuple(a), tuple(b), 0, 8, cv2.LINE_AA)
    if filled:
        cv2.rectangle(canvas, (120 * 6, 90 * 6), (205 * 6, 190 * 6), 0, -1)
    gray = cv2.resize(canvas, (330, 280), interpolation=cv2.INTER_AREA)
    prims = [
        dict(p, id=i, bbox=_prim_bbox(p), cluster_id="") for i, p in enumerate(raw)
    ]
    return gray, prims, [dict(p, semantic="") for p in prims]


def stage(folder):
    gray, prims, raw = drawing()
    image = folder / "drawing.png"
    primary = folder / "primary"
    primary.mkdir()
    cv2.imwrite(str(image), gray)
    cv2.imwrite(str(primary / "text_mask.png"), np.zeros_like(gray))
    (folder / "raw.json").write_text(json.dumps(raw))
    (primary / "ocr_texts.json").write_text(json.dumps({"texts": []}))
    (primary / "primitives.json").write_text(
        json.dumps({"primitives": prims, "width": 330, "height": 280})
    )
    svg = folder / "baseline.svg"
    emit_svg_v4(330, 280, prims, [], svg)
    check = verify_svg_v4(
        svg, gray, primary, prims=prims, tmask=gray < 0, render_images=False
    )
    (primary / "pipeline_v4_summary.json").write_text(
        json.dumps({"verification": check})
    )
    (folder / "manifest.json").write_text(json.dumps(manifest(image, folder)))
    return image


def decision(**options):
    return dict(
        {
            "id": "R1",
            "class": "lift",
            "weight": "right",
            "entry": "left",
            "confidence": "high",
            "detail": "Side outline visible",
        },
        **options,
    )


class TestLift(unittest.TestCase):
    def test_rotations_and_stable_ownership(self):
        for angle in (0, 1.5, 2.2, 15, 45, 90, 135, 182, 359.6):
            with self.subTest(angle=angle):
                g, prims, raw = drawing(angle)
                before = json.dumps(prims)
                found = frames(g, raw)
                self.assertEqual(len(found), 1)
                f = found[0]
                self.assertLess(np.linalg.norm(f.center - [165, 140]), 1)
                self.assertAlmostEqual(min(f.width, f.height), 72, delta=1)
                self.assertEqual(len(counterboxes(g, f)), 1)
                parts = assemblies(g, prims, found)
                proposals = confirmed(prims, parts)
                self.assertEqual(
                    [p.kind for p in proposals], ["cabin", "counterweight"]
                )
                self.assertEqual(
                    sorted(i for p in proposals for i in p.remove), list(range(10))
                )
                self.assertEqual(json.dumps(prims), before)
                self.assertEqual(confirmed(prims, parts * 2), [])
                self.assertEqual(
                    apply(prims, proposals), {"cabin": 1, "counterweight": 1}
                )
                self.assertEqual(
                    sum(
                        p["semantic"] == "grid" and not p.get("deleted") for p in prims
                    ),
                    2,
                )

    def test_weak_and_solid_evidence(self):
        for options in [{"single": True}, {"filled": True}]:
            g, _, raw = drawing(**options)
            self.assertEqual(frames(g, raw), [])
        g, ps, raw = drawing(weight=False)
        found = frames(g, raw)
        self.assertEqual(len(found), 1)
        a = assemblies(g, ps, found)
        self.assertEqual(pick(a, [None], "geometry"), [])
        self.assertEqual(pick(a, [decision()], "joint"), [])
        self.assertIsNone(_match(np.full_like(g, 255), ps, cabin(found[0]), "cabin"))

    def test_detector_evidence_is_optional_only_in_experiment(self):
        g, ps, raw = drawing(label="opening")
        found = frames(g, raw)
        a = assemblies(g, ps, found)
        self.assertEqual(confirmed(ps, a), [])
        self.assertEqual(len(pick(a, [decision()], "joint")), 2)
        self.assertEqual(pick(a, [None], "joint"), [])
        tag = pick(a, [decision()], "labels")
        self.assertEqual(sum(len(p.labels) for p in tag), 10)
        self.assertFalse(any(p.add or p.remove for p in tag))
        self.assertEqual(pick(a, [decision(weight="top")], "joint"), [])

    def test_missing_duplicate_and_inconsistent_rows(self):
        for obj in (
            decision(confidence="low"),
            decision(**{"class": "void"}),
            decision(entry=None),
            decision(detail="  "),
            decision(weight="up"),
            decision(id="R3"),
        ):
            self.assertEqual(parse_plan({"objects": [obj]}, 1), [None])
        self.assertEqual(
            parse_plan({"objects": [decision(), decision()]}, 2), [None, None]
        )
        self.assertEqual(parse_plan(None, 1), [None])
        response = {"objects": [decision(entry="right")]}
        self.assertEqual(parse_plan(response, 1), [None])
        self.assertEqual(
            parse_plan(response, 1, allow_partial=True),
            [{"weight": "right", "entry": "none"}],
        )

    def test_grid_and_spanning_segments_protected(self):
        g, ps, raw = drawing()
        items = cabin(frames(g, raw)[0])
        ps[0]["semantic"] = "grid"
        ps[1]["deleted"] = True
        p = line((60, 98), (230, 98), "wall")
        ps.append(dict(p, id=len(ps), bbox=_prim_bbox(p)))
        self.assertEqual(_aligned(ps, items), [2, 3, 4, 5])

    def test_offline_reversible_and_trace_bound_to_image(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            image = stage(folder)
            original = folder / "baseline.svg"
            new = folder / "out.svg"
            result = all_tools(image, folder, new, lifts=True)
            self.assertEqual(result["applied"], ["lifts"])
            self.assertNotEqual(new.read_bytes(), original.read_bytes())
            with patch("bench_agent_all_tools.safe_check", return_value=False):
                result = all_tools(image, folder, new, lifts=True)
            self.assertEqual(result["rejected"], {"lifts": "verification"})
            self.assertEqual(new.read_bytes(), original.read_bytes())
            with self.assertRaises(ReplayMismatch):
                request(image, folder, folder / "preview", None, {"calls": []})
            cv2.imwrite(str(image), np.zeros((280, 330), np.uint8))
            with self.assertRaises(ValueError):
                all_tools(image, folder, new, lifts=True)
            self.assertEqual(new.read_bytes(), original.read_bytes())


class TestOwnership(unittest.TestCase):
    def test_fixed_enclosure_and_reordered_answers(self):
        a = decision(**{"class": "fixed_enclosure"})
        b = decision(id="R2", **{"class": "column_outline"})
        rows = {"objects": [b, a]}
        self.assertEqual(
            read_roles(rows, 2, relations=True), ["wall", "concrete_column"]
        )
        self.assertEqual(read_roles(rows, 2), [None, None])
        for record in [
            dict(a, id="R4"),
            dict(a, confidence="low"),
            dict(a, detail=""),
            dict(a, **{"class": []}),
        ]:
            self.assertEqual(
                read_roles({"objects": [record]}, 1, relations=True), [None]
            )
        self.assertEqual(
            read_roles({"objects": [a, a]}, 2, relations=True), [None, None]
        )

    def test_geometry_only_attaches_unclaimed_strokes(self):
        gray, prims, raw = drawing()
        p = confirmed(prims, assemblies(gray, prims, frames(gray, raw)))

        def add(q):
            prims.append(dict(q, id=len(prims), bbox=_prim_bbox(q)))

        self.assertEqual(residuals(gray.shape, prims, p), [])
        add(line((106, 85), (210, 85), "elevator"))
        target = len(prims) - 1
        add(line((18, 240), (100, 240), "elevator"))
        add(line((100, 145), (102, 144), "elevator"))
        rows = residuals(gray.shape, prims, p)
        self.assertEqual([r.ids for r in rows], [(target,)])
        role = geometric_role(prims, rows[0])
        self.assertEqual(role, "wall")
        self.assertEqual(
            refine_lifts(gray.shape, prims, p)[-1].labels, {target: "wall"}
        )
        self.assertFalse(transfer(prims, rows, ["stairs"], "model"))
        self.assertFalse(transfer(prims, rows, ["elevator"], "model"))
        self.assertFalse(transfer(prims, rows, [None], "model"))
        prims[target]["semantic"] = "grid"
        self.assertFalse(transfer(prims, rows, ["wall"], "model"))

    def test_score_check_requires_same_source_set_and_all_requested_arms(self):
        with TemporaryDirectory() as d:
            archive = Path(d)
            frozen = {
                "summary": {"a": 3, "full_a": 4},
                "tasks": {"one": {"a": 1, "full_a": 2}},
            }
            (archive / "results.json").write_text(json.dumps(frozen))
            current = {"summary": {"a": 3}, "tasks": {"one": {"a": 1}}}
            check_replay(current, archive)
            for other in (
                {"tasks": {}},
                {"tasks": {"one": {"a": 2}}},
                {"summary": {"a": 4}},
            ):
                with self.assertRaises(ReplayMismatch):
                    check_replay({**current, **other}, archive)
