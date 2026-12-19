"""Synthetic regressions for the experimental ablations and blind object matching."""

import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP / "png2svg_kit"), str(EXP / "scripts")]

import bench_agent_symbols
import bench_v4
import pack_preliminary
import pipeline_agent
import run_local_drawings
from agent_assemblies import parking
from agent_focus import decisions
from agent_planner import Planner, ReplayMismatch, deepseek_client
from agent_symbols import find_families
from bench_agent_attribution import lineage
from bench_agent_context import PairedPlanner, symbols
from bench_agent_regions import relocate
from bench_agent_symbols import assignments, original_arms, read_votes, remap
from cad_blocks import line
from svg_compiler_v4 import _prim_bbox
from vlm_reviewer import VLMConfig


class TestRawObjects(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((530, 800), 255, np.uint8)
        self.prims = symbols("parking", 0)
        self.raw = [dict(p, semantic="") for p in self.prims]
        self.objects = find_families(self.raw, self.gray.shape)[0]

    def test_rotated_bays_and_elevator_negatives(self):
        for angle in (0, 15, 90):
            for negative in (False, True):
                p = symbols("parking", angle, negative)
                raw = [dict(q, semantic="") for q in p]
                options = parking(self.gray, raw, p, [])
                self.assertEqual(bool(options), not negative)
                for obj in options:
                    self.assertEqual(set(obj.labels.values()), {"parking_space"})

    def test_reordered_split_strokes_and_crossing_lines(self):
        obj = self.objects[0]
        src = [self.prims[i] for i in obj.ids]
        q = src[0]
        start = (q["x1"], q["y1"])
        end = (q["x2"], q["y2"])
        middle = np.mean([start, end], axis=0)
        rebuilt = [
            line((0, 0), (799, 529), "wall"),
            *src[1:],
            line(start, middle, "bed"),
            line(middle, end, "bed"),
        ]
        rebuilt = [
            dict(p, id=i, bbox=_prim_bbox(p), cluster_id="")
            for i, p in enumerate(rebuilt)
        ]
        self.assertEqual(remap(self.raw, rebuilt, obj), list(range(1, len(rebuilt))))
        for p in rebuilt[2:]:
            p["deleted"] = True
        self.assertEqual(remap(self.raw, rebuilt, obj), [])

    def test_two_votes_required_and_no_edits_to_protected_geometry(self):
        pair = ("parking_space", "parking_space")
        orig = json.dumps(self.prims)
        changes, info = assignments(self.raw, self.prims, self.objects, pair)
        self.assertEqual(info["mapped"], len(self.objects))
        self.assertEqual(len(changes["model"]), len(self.prims))
        self.assertFalse(changes["majority"])
        self.assertEqual(json.dumps(self.prims), orig)
        conflict, _ = assignments(
            self.raw, self.prims, self.objects, ("bed", "parking_space")
        )
        self.assertFalse(conflict["model"])
        self.prims[0]["semantic"] = "grid"
        protected, _ = assignments(self.raw, self.prims, self.objects, pair)
        self.assertNotIn(0, protected["model"])

    def test_row_id_and_order(self):
        tags = {"R1": 1, "R2": 0}
        first = {"id": "R1", "confidence": "high", "class": "bed"}
        second = {"id": "R2", "confidence": "low", "class": "toilet"}
        self.assertEqual(read_votes({"objects": [second, first]}, tags), {1: "bed"})
        for rows in ([first], [first, first], [dict(first, id="R5"), second], []):
            self.assertFalse(read_votes({"objects": rows}, tags))

    def test_expand_changes_only_the_destination_filter(self):
        votes = ("foundation", "foundation")
        base, known = assignments(self.raw, self.prims, self.objects, votes)
        edits, probes = assignments(
            self.raw, self.prims, self.objects, votes, expand=True
        )
        self.assertEqual(base["model"], {})
        self.assertEqual(set(edits["expanded"].values()), {"foundation"})
        full = {
            "hashes": {"model": "h", "expanded": "h2"},
            "edits": edits,
            "families": [probes],
        }
        self.assertEqual(
            original_arms(full),
            {"hashes": {"model": "h"}, "edits": base, "families": [known]},
        )
        self.assertIn("expanded", full["hashes"])
        for pair in (("foundation", "wall"), ("invalid", "invalid"), (None, None)):
            out, _ = assignments(self.raw, self.prims, self.objects, pair, expand=True)
            self.assertFalse(out["expanded"])


class TestDatasetIntegrity(unittest.TestCase):
    def test_relative_manifest_is_portable_and_detects_edits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "public"
            dataset.mkdir()
            drawing = dataset / "drawing.png"
            drawing.write_bytes(b"original")
            manifest = root / "checksums.txt"
            digest = hashlib.sha256(drawing.read_bytes()).hexdigest()
            manifest.write_text(f"{digest}  public/drawing.png\n")
            with patch.multiple(
                bench_v4, ROOT=root, DATASET=dataset, DATASET_SHA_BASELINE=manifest
            ):
                self.assertTrue(bench_v4.check_dataset_integrity()["ok"])
                drawing.write_bytes(b"changed")
                result = bench_v4.check_dataset_integrity()
                self.assertFalse(result["ok"])
                self.assertEqual(result["modified"], [str(drawing)])


class TestModelBoundary(unittest.TestCase):
    def test_single_image_cli_rejects_other_data_before_opening_a_connection(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            image = folder / "input.png"
            image.touch()
            argv = ["agent", str(image), "out.svg", "--work-dir", tmp, "--live"]
            with (
                patch.object(sys, "argv", argv),
                patch.object(pipeline_agent, "deepseek_client") as factory,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                pipeline_agent.main()
            self.assertIn("verified public", err.getvalue())
            factory.assert_not_called()

    def test_deepseek_rejects_model_substitution_and_redirects(self):
        conf = VLMConfig(
            "https://example.invalid/v1", "dummy", "deepseek/deepseek-v4.1-flash"
        )
        with patch("agent_planner.resolve_vlm_config", return_value=conf):
            client = deepseek_client()
            self.assertEqual(client.config.model, conf.model)
            self.assertEqual(client.config.max_tokens, 1400)
            self.assertEqual(client._session.max_redirects, 0)
            client._session.close()
            conf.model = "other/model"
            with self.assertRaisesRegex(ValueError, "DeepSeek"):
                deepseek_client()
            conf.model = "deepseek-chat"
            conf.base_url = "http://example.invalid"
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                deepseek_client()

    def test_public_only_route_rejects_another_dataset_before_client_creation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset = root / "001/input/drawing.png"
            asset.parent.mkdir(parents=True)
            asset.touch()
            argv = [
                "test",
                tmp,
                "--prepared",
                tmp,
                "--out",
                str(root / "out"),
                "--live-public",
                tmp,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(bench_agent_symbols, "deepseek_client") as factory,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                bench_agent_symbols.main()
            self.assertIn("verified public", err.getvalue())
            factory.assert_not_called()
            self.assertFalse((root / "out").exists())

    def test_all_sources_checked_before_live_batch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in ("a", "b"):
                img = root / item / "input/drawing.png"
                img.parent.mkdir(parents=True)
                img.touch()
            argv = [
                "test",
                tmp,
                "--prepared",
                tmp,
                "--out",
                str(root / "out"),
                "--deepseek",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("agent_planner.deepseek_client") as factory,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                run_local_drawings.main()
            self.assertIn("verified public", err.getvalue())
            factory.assert_not_called()
            with (
                patch.object(sys, "argv", argv),
                patch.object(run_local_drawings, "verify_public"),
                patch("agent_planner.deepseek_client") as factory,
                patch.object(
                    run_local_drawings,
                    "verify_source",
                    side_effect=[None, ValueError("changed")],
                ),
                self.assertRaisesRegex(ValueError, "changed"),
            ):
                run_local_drawings.main()
            factory.assert_not_called()
            self.assertFalse((root / "out").exists())

    def test_role_veto_overrides_high_confidence_object(self):
        tags = {"R1": 0}
        row = {"id": "R1", "confidence": "high", "class": "foundation"}
        for role in ("dimension", "mixed", "note", "unknown", None):
            reply = {"objects": [dict(row, role=role)]}
            self.assertEqual(read_votes(reply, tags), {0: "foundation"})
            self.assertFalse(read_votes(reply, tags, stroke_role=True))
        reply = {"objects": [dict(row, role="component")]}
        self.assertEqual(read_votes(reply, tags, stroke_role=True), {0: "foundation"})

    def test_reuse_only_a_matching_discovery(self):
        client = Mock()
        client.config.model = "deepseek-test"
        result = {
            key: {"visible": True, "evidence": "seen"}
            for key in ("parking", "seating", "cross_marks")
        }
        client.call_json.return_value = (result, {"ok": True})
        plan = Planner(client, 2)
        plan.ask("search", "scan", [])
        prior = {
            "model": client.config.model,
            "calls": [*plan.calls, {"step": "identify", "answer": "must not reuse"}],
        }
        paired = PairedPlanner(client, prior)
        client.reset_mock()
        self.assertEqual(paired.ask("search", "scan", []), result)
        client.call_json.assert_not_called()
        client.call_json.return_value = (
            {"objects": [{"id": "r", "class": "fixture", "confidence": "high"}]},
            {"ok": True},
        )
        paired.ask("identify", "name", [])
        client.call_json.assert_called_once()
        self.assertFalse(paired.remaining)
        with self.assertRaises(ReplayMismatch):
            PairedPlanner(client, prior).ask("search", "different", [])
        with self.assertRaises(ReplayMismatch):
            PairedPlanner(client, dict(prior, model="foreign"))

    def test_purpose_requires_local_and_global_evidence(self):
        expected = {"R1": "cross_marks"}
        row = {
            "id": "R1",
            "class": "mark",
            "confidence": "high",
            "detail": "circle",
            "context": "ceiling layout",
        }
        report = {"purpose": "lighting", "objects": [row]}
        self.assertEqual(decisions(report, expected, purpose=True), ["cross_marks"])
        for edit in (
            {"context": ""},
            {"detail": " "},
            {"class": "fixture"},
            {"confidence": "low"},
        ):
            self.assertFalse(
                decisions(
                    dict(report, objects=[{**row, **edit}]), expected, purpose=True
                )
            )
        self.assertFalse(decisions(dict(report, purpose=None), expected, purpose=True))


class TestMatchedControls(unittest.TestCase):
    def test_effective_lineage_excludes_abandoned_branches(self):
        def revision(step, base, active=None):
            return {
                "step": step,
                "base": base,
                "verified": True,
                "active": active or step,
            }

        trace = {
            "tools": [
                revision("B", "A"),
                revision("C1", "B"),
                revision("C2", "C1", "A"),
                revision("C3", "B"),
            ],
            "stages": {"C": {"revision": "C3"}},
        }
        self.assertEqual([r["step"] for r in lineage(trace)], ["B", "C3"])
        for target in ("C2", "missing"):
            trace["stages"]["C"]["revision"] = target
            with self.assertRaises(ValueError):
                lineage(trace)
        trace["stages"]["C"]["revision"] = "C3"
        trace["tools"][0]["base"] = "C3"
        with self.assertRaises(ValueError):
            lineage(trace)

    def test_only_region_location_changes(self):
        items = [
            {
                "tool": "rescan",
                "route": "architectural",
                "focus": ["stairs"],
                "cells": ["A1", "B2"],
            },
            {"tool": "extend", "focus": ["wall"], "cells": ["E5"]},
        ]
        before = json.dumps(items)
        counts = np.zeros((6, 8), np.int32)
        counts[2:4, 2:4] = 8
        counts[5, 6] = 7
        plan = {"actions": items}
        original = relocate(plan, "model", counts)
        dense = relocate(plan, "density", counts)
        opposite = relocate(plan, "opposite", counts)
        self.assertEqual([r["cells"] for r in dense["actions"]], [["C3", "D4"], ["G6"]])
        self.assertEqual(
            [r["cells"] for r in opposite["actions"]], [["G5", "H6"], ["D2"]]
        )
        for variant in (dense, opposite):
            for src, dst in zip(items, variant["actions"], strict=True):
                self.assertEqual(src, dict(dst, cells=src["cells"]))
        self.assertEqual(json.dumps(original["actions"]), before)
        self.assertEqual(int(counts.sum()), 39)


class TestPackaging(unittest.TestCase):
    def test_mismatched_trace_prevents_writing_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            svg = root / "test.svg"
            svg.write_text("<svg/>")
            sha = hashlib.sha256(svg.read_bytes()).hexdigest()
            report = {"source_sha256": "s", "sha256": sha}
            trace = {"source_sha256": "s", "stages": {"C": {"sha256": "wrong"}}}
            (root / "test").mkdir()
            (root / "test/trace.json").write_text(json.dumps(trace))
            with (
                patch.object(pack_preliminary, "NAMES", ("test.svg",)),
                patch.object(pack_preliminary, "inspect_svg", return_value=report),
                patch.dict(sys.modules, {"svg_scorer_core": object()}),
                self.assertRaisesRegex(ValueError, "trace"),
            ):
                pack_preliminary.package(root, root, root / "out.zip", root)
            self.assertFalse((root / "out.zip").exists())
