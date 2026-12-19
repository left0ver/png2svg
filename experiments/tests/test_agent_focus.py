"""Blind model decision tests using programmatically drawn objects."""

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP / "png2svg_kit"), str(EXP / "scripts")]
from agent_assemblies import cross_marks, round_seating
from agent_focus import align_repeat, decisions, execute
from agent_planner import FOCUS_TOOLS, Planner, ReplayMismatch, valid_reply
from cad_blocks import chain, circle, line
from run_local_drawings import manifest, verify_source
from svg_compiler_v4 import _prim_bbox, draw_prim, emit_svg_v4, verify_svg_v4


def draw(items):
    gray = np.full((270, 470), 255, np.uint8)
    prims = []
    for i, p in enumerate(items):
        draw_prim(gray, p, 0, 0, 1.0, (0, 0, 0), 1)
        prims.append(dict(p, id=i, bbox=_prim_bbox(p), cluster_id=""))
    return gray, prims


def dining(centers=(115, 340), n=6, angle=0, filled=False):
    items = []
    r = 24
    for x in centers:
        y = 130
        items.append(circle(x, y, r, "annotation"))
        if filled:
            items.extend(
                [line((x - 13, y + i), (x + 13, y + i), "grid") for i in range(-5, 6)]
            )
        for a in angle + np.arange(n) * 2 * math.pi / n:
            u = np.array([math.cos(a), math.sin(a)])
            v = np.array([-u[1], u[0]])
            center = np.array([x, y]) + u * r * 1.61
            corners = [
                center + u * d + v * e
                for d, e in [(6, 7), (-6, 7), (-6, -7), (6, -7), (6, 7)]
            ]
            items.extend(chain(corners, "toilet"))
    return draw(items)


def marks(last_arm=True):
    items = []
    for x in range(70, 400, 75):
        items.append(circle(x, 100, 11, "sink"))
        items.append(line((x - 14, 100), (x + 14, 100), "sink"))
        items.append(line((x, 86), (x, 114 if last_arm else 100), "sink"))
    return draw(items)


def setup_drawing(root):
    gray, prims = dining()
    source = root / "drawing.png"
    primary = root / "primary"
    primary.mkdir()
    cv2.imwrite(str(source), gray)
    cv2.imwrite(str(primary / "text_mask.png"), np.zeros_like(gray))
    raw = [dict(q, semantic="") for q in prims]
    (root / "raw.json").write_text(json.dumps(raw))
    (primary / "ocr_texts.json").write_text(json.dumps({"texts": []}))
    (primary / "primitives.json").write_text(
        json.dumps(
            {"primitives": prims, "geo_meta": {"drawing_subtype": "architectural"}}
        )
    )
    target = root / "baseline.svg"
    emit_svg_v4(gray.shape[1], gray.shape[0], prims, [], target)
    check = verify_svg_v4(
        target, gray, primary, prims=prims, tmask=gray == 0, render_images=False
    )
    (primary / "pipeline_v4_summary.json").write_text(
        json.dumps({"verification": check})
    )
    (root / "manifest.json").write_text(json.dumps(manifest(source, root)))
    return source


def replies():
    return [{"id": k, "class": "dining", "confidence": "high"} for k in ["R1", "R2"]]


def run_synthetic(source, path, answer):
    client = Mock()
    plan = {
        k: {
            "visible": k == "seating",
            "evidence": "round group" if k == "seating" else "",
        }
        for k in FOCUS_TOOLS
    }
    client.call_json.side_effect = [
        (plan, {"ok": True}),
        (answer, {"ok": True}),
    ]
    path.mkdir()
    output = execute(source, source.parent, path, Planner(client, 2))
    return output, client


class TestAssemblies(unittest.TestCase):
    def test_slot_alignment_only_changes_previews(self):
        lines = [line((100, y), (210, y), "bed") for y in (60, 110, 160)]
        slashes = [line((100, y), (210, y + 50), "bed") for y in (60, 110)]
        tile = np.arange(16, dtype=np.uint8).reshape(4, 4)
        original = json.dumps(lines + slashes)
        self.assertEqual(
            align_repeat([tile], lines + slashes[:1])[0].tolist(), tile.tolist()
        )
        self.assertEqual(
            align_repeat([tile], lines + slashes)[0].tolist(),
            np.rot90(tile, -1).tolist(),
        )
        self.assertEqual(json.dumps(lines + slashes), original)

    def test_centered_seating_needs_repetition_and_empty_center(self):
        for angle in (0, 0.35):
            gray, prims = dining(angle=angle)
            proposals = round_seating(gray, prims)
            self.assertEqual(len(proposals), 2)
            for p in proposals:
                self.assertEqual(list(p.labels.values()).count("table"), 1)
                self.assertEqual(list(p.labels.values()).count("chair"), 24)
        self.assertFalse(round_seating(*dining(centers=[100])))
        self.assertFalse(round_seating(*dining(filled=True)))

    def test_cross_needs_four_arms_and_repeated_examples(self):
        gray, prims = marks()
        props = cross_marks(gray, prims)
        self.assertEqual(len(props), 5)
        for p in props:
            self.assertEqual([z["type"] for z in p.add], ["line", "line", "circle"])
            self.assertEqual(len(p.remove), 3)
        self.assertFalse(cross_marks(gray, prims[:6]))
        self.assertFalse(cross_marks(*marks(last_arm=False)))
        self.assertFalse(cross_marks(np.full_like(gray, 255), prims))

    def test_incomplete_or_conflicting_classifications(self):
        expected = {"R1": "seating", "R2": "seating"}
        a, b = replies()
        for rows in (
            [],
            [a],
            [a, a],
            [a, dict(b, id="R3")],
            [a, dict(b, confidence="low")],
            [a, dict(b, **{"class": "fixture"})],
        ):
            self.assertEqual(decisions({"objects": rows}, expected), [])
        self.assertEqual(decisions({"objects": [b, a]}, expected), ["seating"])
        for invalid in (None, [], [a, a], [a, {}], [dict(a, confidence=1)]):
            self.assertFalse(valid_reply("identify", {"objects": invalid}))
        plan = {k: {"visible": False, "evidence": ""} for k in FOCUS_TOOLS}
        self.assertTrue(valid_reply("search", plan))
        for invalid in (
            None,
            "parking",
            {"visible": "true"},
            {"evidence": {}, "visible": True},
        ):
            self.assertFalse(valid_reply("search", dict(plan, parking=invalid)))

    def test_blind_replay_and_input_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = setup_drawing(root)
            verify_source(img, root)
            tr, client = run_synthetic(img, root / "live", {"objects": replies()})
            self.assertEqual(tr["accepted"], ["seating"])
            self.assertEqual(
                tr["tools"]["seating"]["relabel"], {"table": 2, "chair": 48}
            )
            self.assertNotEqual(
                tr["stages"]["A"]["sha256"], tr["stages"]["C"]["sha256"]
            )
            for call in client.call_json.call_args_list:
                self.assertNotIn("toilet", call.kwargs["user_text"])
            stage = root / "replay"
            stage.mkdir()
            again = execute(img, root, stage, Planner(None, 2, tr["calls"]))
            self.assertEqual(tr["stages"], again["stages"])
            with self.assertRaises(ReplayMismatch):
                execute(img, root, stage, Planner(None, 2, tr["calls"][:-1]))
            (root / "raw.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "Changed"):
                verify_source(img, root)

    def test_invalid_or_rejected_falls_back_to_identical_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = setup_drawing(root)
            for i, answer in enumerate(
                [{}, {"objects": replies()[:1]}, {"objects": replies()}]
            ):
                with patch("agent_focus.safe_check", return_value=False) as veto:
                    tr, _ = run_synthetic(img, root / str(i), answer)
                self.assertEqual(veto.called, i == 2)
                self.assertEqual(tr["fallback"], i == 0)
                self.assertFalse(tr["accepted"])
                self.assertEqual(tr["stages"]["A"], tr["stages"]["C"])
