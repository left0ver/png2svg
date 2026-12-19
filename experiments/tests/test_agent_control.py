"""Tests for the model/algorithm boundary. Uses synthetic drawings only."""

import copy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "png2svg_kit"))
from agent_parking import parking_changes
from agent_planner import Planner, drawing_cues, loopback_client
from agent_regions import cell_box, region_labels
from agent_symbols import find_families, symbol_edits, symbol_sheet
from agent_workspace import Revision, Workspace
from cad_blocks import arc, line
from pipeline_agent import run
from semantic_v4 import classify_drawing_type, include_detached_wings
from svg_compiler_v4 import _prim_bbox


def indexed(items):
    return [
        dict(p, id=i, bbox=_prim_bbox(p), cluster_id="") for i, p in enumerate(items)
    ]


def bays():
    items = []
    for x in (35, 225, 415):
        items.extend(line((x + i * 48, 60), (x + i * 48, 164), "bed") for i in range(4))
        items.extend(
            line((x + i * 48, 164), (x + (i + 1) * 48, 60), "bed") for i in range(3)
        )
        items.extend(line((x, y), (x + 144, y), "bed") for y in (60, 164))
    return indexed(items)


class TestBoundary(unittest.TestCase):
    def test_whitespace_inside_item_not_between_items(self):
        words = [
            {"text": x}
            for x in ("JLM-8", "FHM1", "A7", "Φ14", "车库", "9@250*168", "上12步")
        ]
        dtype, _, counts = classify_drawing_type([], words, 1, 0, (0, 0, 300, 300))
        self.assertEqual(dtype, "architectural")
        self.assertEqual(counts["beam_codes"], 0)
        self.assertEqual(counts["beam_rebar_strict"], 0)
        self.assertEqual(counts["steel_codes"], 0)
        self.assertEqual(
            drawing_cues(words)["ocr_occurrences_including_repeats"]["steel_framing"], 0
        )
        words = [{"text": "3 C 25"}] * 6
        _, sub, counts = classify_drawing_type([], words, 0, 0, (0, 0, 300, 300))
        self.assertEqual(sub, "structural_beam_rebar")
        self.assertEqual(counts["beam_rebar_strict"], 6)

    def test_isolated_compass_does_not_expand_the_plan(self):
        env = (500, 200, 700, 600)
        arcs = indexed(
            [
                arc((100 + 90 * (i % 4), 300 + 55 * (i // 4)), 20, 0, np.pi / 2, "")
                for i in range(16)
            ]
        )
        self.assertEqual(include_detached_wings(arcs[:3], env, 800, 800), env)
        new = include_detached_wings(arcs, env, 800, 800)
        self.assertLess(new[0], 100)
        self.assertEqual(new[1:], env[1:])

    def test_no_room_in_footings_without_local_evidence(self):
        gray = np.full((300, 600), 255, np.uint8)
        action = {"tool": "rescan", "focus": ["wall"], "route": "architectural"}
        prims = indexed([line((20, 30), (200, 30), "wall")])
        with patch("agent_regions.rescan") as solver:
            with self.assertRaisesRegex(ValueError, "room evidence"):
                region_labels(
                    action,
                    gray,
                    None,
                    [{"cx": 400, "cy": 50, "text": "办公室"}],
                    prims,
                    {"drawing_subtype": "structural_foundation"},
                    (0, 0, 300, 300),
                )
            solver.assert_not_called()

    def test_no_free_new_class_from_crop(self):
        with patch("agent_regions.rescan") as solver:
            prims = indexed([line((20, 30), (200, 30), "wall")])
            region_labels(
                {
                    "tool": "rescan",
                    "focus": ["wall", "opening"],
                    "route": "architectural",
                },
                np.zeros((400, 400), np.uint8),
                None,
                [],
                prims,
                {},
                (0, 0, 300, 200),
            )
            self.assertEqual(solver.call_args.args[-1], {"wall"})

    def test_valid_cell_span_despite_odd_rounded_size(self):
        cell_box(["A1", "D6"], (901, 1327))
        with self.assertRaises(ValueError):
            cell_box(["A1", "E5"], (901, 1327))

    def test_invalid_json_object_stops_planner(self):
        client = Mock()
        client.call_json.return_value = ({"actions": "fill all"}, {"ok": True})
        p = Planner(client, 4)
        self.assertEqual(p.ask("review", "choose", []), {})
        self.assertFalse(p.remaining)
        self.assertTrue(p.failed)

    def test_local_port_cannot_redirect_or_read_proxy_configuration(self):
        with patch.dict(
            "os.environ",
            {
                "PNG2SVG_VLM_API_KEY": "unrelated",
                "HTTP_PROXY": "http://invalid.example",
            },
        ):
            client = loopback_client(19872, "test")
            self.assertFalse(client._session.trust_env)
            self.assertEqual(client._session.max_redirects, 0)
            self.assertEqual(client.config.base_url, "http://127.0.0.1:19872/v1")
            self.assertEqual(client.config.api_key, "local-only")
            client._session.close()
        with self.assertRaises(ValueError):
            loopback_client(65536, "x")

    def test_protect_saved_checkpoints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input.png").touch()
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                run(
                    root / "input.png",
                    root / "work/A.svg",
                    root / "work",
                    "route",
                    None,
                    "test",
                )


class TestRepeatedSymbols(unittest.TestCase):
    def test_parking_bank_overrides_bad_detector_labels_but_protects_grid(self):
        prims = bays()
        raw = [dict(p, semantic="") for p in prims]
        prims[0]["semantic"] = "grid"
        shape = (340, 650)
        changes = parking_changes(raw, prims, shape, (0, 0, 620, 180))
        self.assertEqual(set(changes), set(range(1, len(raw))))
        self.assertEqual(set(changes.values()), {"parking_space"})
        self.assertEqual(prims[1]["semantic"], "bed")
        limited = parking_changes(raw, prims, shape, (0, 0, 200, 180))
        self.assertTrue(all(i < 9 for i in limited))

    def test_parallel_lines_alone_are_not_marked_bays(self):
        raw = indexed([line((x, 20), (x, 200), "") for x in range(0, 800, 90)])
        self.assertEqual(
            parking_changes(raw, raw, (400, 800), (0, 0, 800, 400), garage_cue=True), {}
        )

    def test_family_matching_uses_geometry_and_requires_confirmation(self):
        prims = bays()
        families = find_families(prims, (400, 800))
        self.assertEqual(len(families), 1)
        with TemporaryDirectory() as tmp:
            seen = symbol_sheet(
                np.full((400, 800), 255, np.uint8),
                prims,
                families,
                Path(tmp) / "items.png",
            )
        self.assertEqual(seen["S1"]["instances"], 3)
        action = {"family": "S1", "label": "parking_space", "confidence": "high"}
        self.assertEqual(len(symbol_edits(action, prims, seen)), len(prims))
        with self.assertRaises(ValueError):
            symbol_edits(dict(action, confidence="low"), prims, seen)
        with self.assertRaises(ValueError):
            symbol_edits(dict(action, family="S2"), prims, seen)
        prims[2]["deleted"] = True
        with self.assertRaises(ValueError):
            symbol_edits(action, prims, seen)

    def test_rollback_to_alternative_preserves_original_decision(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            prims = bays()
            meta = {
                "drawing_type": "architectural",
                "drawing_subtype": "architectural",
                "automatic_subtype": "structural_steel",
            }
            checks = {"strict_valid": True, "rendered_geo_4px": {"f1": 99.5}}
            rev = Revision(prims, meta, checks, p / "A.svg", p)
            gray = np.full((400, 800), 255, np.uint8)
            w = Workspace(p, gray, [], [], gray == 0, rev)
            other = dict(
                meta, drawing_type="structural", drawing_subtype="structural_steel"
            )
            with (
                patch.object(
                    w, "alternate", return_value=(copy.deepcopy(prims), other, p)
                ),
                patch.object(w, "verify", return_value=checks),
            ):
                w.compare_routes()
                self.assertEqual(w.current, "A")
                self.assertIn("alternate", w.versions)
                w.execute("C1", {"base": "alternate", "actions": []})
                self.assertEqual(w.current, "alternate")
                self.assertEqual(w.versions["A"].meta["drawing_type"], "architectural")
                self.assertEqual(
                    w.versions["alternate"].meta["drawing_type"], "structural"
                )
