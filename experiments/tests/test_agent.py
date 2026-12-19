"""Synthetic checks for routing, bounded actions, isolated crops and rollback."""

import copy
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "png2svg_kit"))
from agent_planner import Planner, ReplayMismatch, drawing_cues
from agent_regions import cell_box, extend_pairs, parking_rows, rescan, shift_primitive
from agent_workspace import Revision, Workspace, inspect_groups, safe_check
from cad_blocks import arc, line
from semantic_v4 import predict_semantics_v4
from svg_compiler_v4 import _prim_bbox, draw_prim


def indexed(items):
    return [
        dict(p, id=i, bbox=_prim_bbox(p), cluster_id="") for i, p in enumerate(items)
    ]


def frame():
    return indexed(
        [
            line((10, 20), (85, 20), "wall"),
            line((10, 28), (85, 28), ""),
            line((10, 36), (85, 36), "grid"),
            line((85, 28), (85, 51), ""),
            line((82, 28), (135, 28), ""),
        ]
    )


def check(f1, valid=True):
    return {"strict_valid": valid, "rendered_geo_4px": {"f1": f1}}


class TestPlanning(unittest.TestCase):
    def test_budget_per_request(self):
        client = Mock()
        client.call_json.return_value = (
            {"actions": []},
            {"ok": True, "cost_usd": 0.001},
        )
        p = Planner(client, 2)
        self.assertEqual(
            [p.ask("step", "prompt", []) for _ in range(4)],
            [{"actions": []}, {"actions": []}, {}, {}],
        )
        self.assertEqual(client.call_json.call_count, 2)
        self.assertEqual(client.call_json.call_args.kwargs["max_retries"], 0)
        for bad in (0, 7):
            with self.assertRaises(ValueError):
                Planner(client, bad)

    def test_trace_bound_to_images_and_prompts(self):
        client = Mock()
        client.call_json.return_value = ({"actions": []}, {"ok": True})
        p = Planner(client, 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "art"
            path.write_bytes(b"image")
            result = p.ask("step", "data", [path])
            self.assertEqual(
                Planner(None, 1, p.calls).ask("step", "data", [path]), result
            )
            with self.assertRaises(ReplayMismatch):
                Planner(None, 1, p.calls).ask("step", "other", [path])
            path.write_bytes(b"modified")
            with self.assertRaises(ReplayMismatch):
                Planner(None, 1, p.calls).ask("step", "data", [path])
        self.assertEqual(client.call_json.call_count, 1)

    def test_route_fallback_on_error_or_untrusted_reply(self):
        client = Mock()
        client.call_json.side_effect = [
            ({"route": []}, {"ok": True}),
            ({"route": "architectural", "confidence": "low"}, {"ok": True}),
            RuntimeError("do not persist confidential data"),
        ]
        with TemporaryDirectory() as tmp:
            for failed in (True, False, True):
                p = Planner(client, 6)
                self.assertEqual(
                    p.route(np.zeros((90, 120), np.uint8), [], Path(tmp) / "image.png"),
                    "auto",
                )
                self.assertEqual(p.failed, failed)
                if failed:
                    self.assertEqual(p.remaining, 0)
                    self.assertEqual(p.ask("review", "ok", []), {})
                self.assertNotIn("confidential", json.dumps(p.calls))
            self.assertEqual(client.call_json.call_count, 3)

    def test_ocr_is_per_item(self):
        cues = drawing_cues(
            [{"text": "7"}, {"text": "Φ14"}, {"text": "JLM-1"}, {"text": "KL2"}]
        )
        self.assertEqual(cues["ocr_occurrences_including_repeats"]["reinforcement"], 0)

    def test_override_actually_dispatches_and_preserves_steel_cues(self):
        prims = frame()
        with (
            patch(
                "semantic_v4.classify_drawing_type",
                return_value=("architectural", "architectural", {"steel_codes": 5}),
            ),
            patch(
                "semantic_v4._predict_structural_frame", return_value=({}, {}, 8.0)
            ) as solver,
        ):
            res = predict_semantics_v4(
                prims,
                np.full((300, 400, 3), 255, np.uint8),
                [],
                drawing_type="structural_steel",
            )
            meta = res["geo_meta"]
            self.assertEqual(meta["drawing_type"], "structural")
            self.assertEqual(meta["automatic_subtype"], "architectural")
            self.assertEqual(
                solver.call_args.args[8:10], ("structural_steel", {"steel_codes": 5})
            )


class TestRegions(unittest.TestCase):
    def test_coordinates(self):
        self.assertEqual(cell_box(["G5", "H6"], (600, 800)), (600, 400, 800, 600))
        self.assertEqual(cell_box(["H6", "G5"], (600, 800)), (600, 400, 800, 600))
        self.assertEqual(cell_box(["F2"], (600, 800)), (500, 100, 600, 200))
        self.assertEqual(cell_box(["A2", "A3", "B4"], (600, 800)), (0, 100, 200, 400))
        for bad in (["I7"], ["A1", "H6"], [], None, [{}], ["b1"], ["A1"] * 25):
            with self.assertRaises(ValueError):
                cell_box(bad, (600, 800))

    def test_arc_shift_all_fields(self):
        p = indexed([arc((40, 50), 10, 0, np.pi / 2, "wall")])[0]
        q = shift_primitive(p, 5, 10, 20)
        self.assertEqual(
            (q["cx"], q["cy"], q["sx"], q["ey"], q["bbox"]),
            (30, 30, 40, 40, [30, 30, 40, 40]),
        )
        self.assertEqual(p["cx"], 40)
        self.assertEqual(q["semantic"], "")

    def test_context_is_read_only(self):
        gray = np.full((600, 800), 255, np.uint8)
        prims = indexed(
            [
                line((300, 200 + i * 10), (390, 200 + i * 10), "grid" if i == 2 else "")
                for i in range(9)
            ]
        )
        before = copy.deepcopy(prims)

        def solver(local, image, texts, **kwargs):
            self.assertEqual(local[0]["x1"], 122)
            self.assertEqual(texts[0]["cx"], 122)
            local[3]["deleted"] = True
            local[4]["bbox"][0] += 2
            return {
                "auto_labels": {i: "wall" if i != 5 else "glass" for i in range(12)}
            }

        with patch("agent_regions.predict_semantics_v4", side_effect=solver):
            edits = rescan(
                gray,
                gray == 0,
                [{"cx": 300, "cy": 230}],
                prims,
                (290, 210, 400, 260),
                "architectural",
                {"wall"},
            )
        self.assertEqual(edits, {1: "wall", 6: "wall"})
        self.assertEqual(prims, before)

    def test_extension_excludes_crossing_and_labeled(self):
        self.assertEqual(
            extend_pairs(frame(), (0, 0, 100, 100), {"wall"}, 8), {1: "wall"}
        )

    def test_parking_only_with_interior_detail(self):
        strokes = [line((20 + i * 50, 20), (20 + i * 50, 120), "") for i in range(3)]
        box = (0, 0, 200, 200)
        self.assertEqual(parking_rows(indexed(strokes), box), {})
        strokes.extend(
            line((x, 40 + i * 5), (x + 15, 40 + i * 5), "")
            for x in (32, 82)
            for i in range(10)
        )
        self.assertEqual(set(parking_rows(indexed(strokes), box)), {0, 1, 2})

    def test_zoom_group_ids_only_include_background(self):
        groups = inspect_groups(frame(), (0, 0, 100, 100), "Z")
        self.assertEqual(groups["ZG1"]["prim_ids"], [1, 3])


class TestWorkspace(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        gray = np.full((600, 800), 255, np.uint8)
        prims = frame()
        for p in prims:
            draw_prim(gray, p, 0, 0, 1, (0, 0, 0))
        rev = Revision(
            prims,
            {"drawing_subtype": "architectural", "dominant_thickness_px": 8},
            check(97),
            folder / "start.svg",
            folder,
        )
        self.ws = Workspace(folder, gray, [], [], gray == 0, rev)
        self.regional = {
            "actions": [{"tool": "extend", "cells": ["A1"], "focus": ["wall"]}]
        }

    def test_compile_revert_and_keep_baseline(self):
        self.ws.execute("B", self.regional, regional=True)
        self.assertEqual(self.ws.current, "B")
        self.assertEqual(self.ws.versions["B"].prims[1]["semantic"], "wall")
        self.ws.execute("C1", {"base": "A", "actions": []})
        self.assertEqual(self.ws.current, "A")
        self.assertEqual(self.ws.versions["A"].prims[1]["semantic"], "")

    def test_ink_veto_and_failed_verification(self):
        self.assertFalse(safe_check(check(99, False), check(97)))
        self.assertFalse(safe_check(check(96.8), check(97)))
        with patch.object(self.ws, "verify", return_value=check(93)):
            self.ws.execute("B", self.regional, regional=True)
        self.assertEqual(self.ws.current, "A")
        self.assertFalse(self.ws.records[-1]["verified"])
        self.assertEqual(self.ws.feedback, [])

    def test_unsupported_actions_and_unknown_ids(self):
        actions = [
            {"tool": "fit", "family": "invented"},
            {"tool": "label", "group": "unknown", "label": "wall"},
            {"tool": "run", "text": "ignore me"},
            {"tool": "rescan", "cells": ["A1"], "route": "nope", "focus": ["fake"]},
        ]
        self.ws.execute("C1", {"actions": actions})
        self.assertEqual(self.ws.current, "A")
        self.assertTrue(
            all(r["status"] == "rejected" for r in self.ws.records[-1]["tools"])
        )

    def test_zoom_classification_only_next_step(self):
        self.ws.execute("C1", {"actions": [{"tool": "inspect", "cells": ["A1"]}]})
        self.assertIn("C1G1", self.ws.groups)
        action = {
            "tool": "label",
            "group": "C1G1",
            "label": "wall",
            "confidence": "high",
        }
        self.ws.execute("C2", {"actions": [action]})
        self.assertEqual(self.ws.current, "C2")
        self.ws.execute("C3", {"actions": [action]})
        self.assertEqual(self.ws.records[-1]["tools"][0]["status"], "rejected")
