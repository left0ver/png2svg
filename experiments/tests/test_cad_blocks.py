"""Synthetic and snapshot tests. No scorer, dataset or remote API needed."""

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "png2svg_kit"))
import cad_review
from cad_blocks import Proposal, apply, arc_chain, fit_pair, line, propose, valid_patch
from cad_structure import score_analytical_hanger
from cad_tools import local_path, run_tool, selection
from svg_compiler_v4 import emit_svg_v4


def _synthetic_junction_patches(n, seed, transverse=False):
    rng = np.random.default_rng(seed)
    z = np.zeros((n, 13, 19), np.float32)
    targets = np.zeros(n, np.float32)
    for i in range(n):
        img = np.zeros((52, 76), np.uint8)
        thick = int(rng.integers(4, 7))
        delta = rng.uniform(-0.65, 0.65, 2)

        def trace(*points, img=img, delta=delta, thick=thick):
            cv2.polylines(
                img,
                [np.int32((np.asarray(points) + [9.5, 6.5] + delta) * 4)],
                False,
                255,
                thick,
                cv2.LINE_AA,
            )

        h = rng.uniform(2.9, 4.1)
        w = rng.uniform(2.7, 4)
        for y in [-h, h]:
            trace((-11, y), (11, y))
        if rng.random() < 0.8:
            trace((0, -8), (0, 8))
        for sign in [-1, 1]:
            if rng.random() < 0.85:
                trace((sign * w, -9), (sign * w, -h))
            if rng.random() < 0.6:
                trace((sign * w, h), (sign * w, 9))
        kind = i % 10
        if kind < 4:
            targets[i] = 1
            d = rng.uniform(1.6, 2.9)
            top = -h + rng.uniform(0.55, 1.65)
            bottom = h - rng.uniform(-0.6, 0.65)
            trace((-w - d - 2, top), (-w - d, top), (-w, bottom), (w, bottom), (w + d, top), (w + d + 2, top))
        elif kind < 9:
            for sign in [-1, 1]:
                if kind == 8 and sign == 1:
                    continue
                a = w if kind < 7 else rng.uniform(3, 7)
                trace((sign * a, -h), (sign * a + rng.uniform(-0.5, 0.5), h))
        if transverse or rng.random() < 0.2:
            y = rng.uniform(-0.55, 0.55) if transverse else rng.uniform(-h, h)
            trace((-11, y), (11, y))
        z[i] = cv2.resize(img, (19, 13), interpolation=cv2.INTER_AREA) / 255
    return z, targets


class GeometryTests(unittest.TestCase):
    def test_synthetic_rims(self):
        for r, angle, stroke in [(18, 0, 1), (24, 30, 1), (34, 90, 2)]:
            gray = np.full((110, 110), 255, np.uint8)
            for factor in (1, 0.68):
                cv2.ellipse(
                    gray,
                    (55, 55),
                    (round(r * factor), round(r * factor * 0.7)),
                    angle,
                    0,
                    360,
                    0,
                    stroke,
                )
            outer, inner = next(fit_pair(gray))
            self.assertLess(max(inner[1]), max(outer[1]))
            arcs = list(arc_chain(outer, (0, 0)))
            for i, a in enumerate(arcs):
                prev = arcs[i - 1]
                self.assertLess(
                    math.dist([prev["ex"], prev["ey"]], [a["sx"], a["sy"]]), 1e-6
                )
                self.assertGreater(a["r"], 0)
            gray[:, 52:58] = 255
            self.assertFalse(list(fit_pair(gray)))

    def test_junction_generalization(self):
        for transverse in (False, True):
            x, y = _synthetic_junction_patches(500, 321, transverse)
            accepted, _ = score_analytical_hanger(x)
            self.assertGreater(accepted[y == 1].mean(), 0.20)
            self.assertGreater(y[accepted].mean(), 0.85)

    def test_blank_and_invalid(self):
        gray = np.full((60, 60), 255, np.uint8)
        self.assertEqual(propose(gray, [], {"drawing_type": "architectural"}, []), [])
        self.assertFalse(
            valid_patch(
                gray, [], Proposal("test", (0, 0, 20, 20), [line((0, 0), (18, 18), "")])
            )
        )
        self.assertFalse(
            valid_patch(
                gray,
                [{"id": 0, "semantic": "grid"}],
                Proposal("test", (0, 0, 20, 20), labels={0: "wall"}),
            )
        )
        self.assertFalse(
            valid_patch(gray, [], Proposal("test", (0, 0, 20, 20), labels={-1: "wall"}))
        )

    def test_no_double_edit(self):
        p = [{"id": 0, "semantic": "wall"}]
        stats = apply(
            p, [Proposal("one", (), labels={0: "bed"}), Proposal("two", (), remove=[0])]
        )
        self.assertEqual(stats, {"one": 1, "conflicts": 1})
        self.assertEqual(p, [{"id": 0, "semantic": "bed"}])


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name)
        self.work = self.cwd / "work"
        self.work.mkdir()
        (self.cwd / "input").mkdir()
        self.gray = np.full((80, 80), 255, np.uint8)
        self.prims = []
        self.props = []
        for i, y in enumerate([12, 60]):
            cv2.line(self.gray, (12, y), (60, y), 0, 1)
            box = (12, y, 60, y)
            self.prims.append(
                dict(line(box[:2], box[2:], ""), bbox=box, id=i, cluster_id="")
            )
            self.props.append(
                Proposal("joist", box, labels={i: "steel_beam"}, review=True)
            )
        self.client = Mock()
        self.client.call_json.return_value = (
            {"choices": [{"id": "R1", "confidence": "high", "choice": "B"}]},
            {"ok": True},
        )

    def simulate(self):
        with patch.object(cad_review, "propose", return_value=self.props):
            stats, _ = cad_review.reconstruct(
                self.gray, self.prims, {}, [], self.work, self.client
            )
        return stats, json.loads((self.work / "block_candidates.json").read_text())

    def test_bad_votes(self):
        vote = {"id": "R1", "confidence": "high", "choice": "B"}
        rows = [{"id": "R1", "kind": "joist"}]
        for choices in (
            [vote, vote],
            [dict(vote, id="bogus")],
            [dict(vote, confidence="low")],
            [dict(vote, choice="C")],
            None,
        ):
            self.assertEqual(cad_review.votes({"choices": choices}, rows), {})

    def test_offline_fallback(self):
        self.client.call_json.side_effect = TimeoutError()
        stats, _ = self.simulate()
        self.assertEqual(stats["error"], "TimeoutError")
        self.assertEqual(stats["selected"], stats["offline"])
        self.assertFalse(self.prims[0]["semantic"])

    def test_replay_and_propagation(self):
        stats, state = self.simulate()
        self.assertEqual(stats["decisions"], {"joist": "B"})
        self.assertEqual(cad_review.replay(state, [])[0], state["before"])
        self.assertEqual(
            cad_review.digest(cad_review.replay(state, ["joist"])[0]),
            state["after_hash"],
        )
        self.assertEqual(
            selection(state, self.props, "cad_propagate_instance", {"instance": 1}),
            {"joist": [0, 1]},
        )
        self.assertEqual(
            selection(
                state,
                self.props,
                "cad_resolve_structure",
                {"family": "joist", "region": [0, 2, 70, 25]},
            ),
            {"joist": [0]},
        )
        with self.assertRaises(ValueError):
            cad_review.replay(state, ["fake"])
        with self.assertRaises(ValueError):
            local_path(self.cwd, "../foo.svg", ".svg")

    def test_round_trip_and_source_guard(self):
        self.simulate()
        image = self.cwd / "input/drawing.png"
        cv2.imwrite(str(image), self.gray)
        out = self.cwd / "out.svg"
        emit_svg_v4(80, 80, self.prims, [], out)
        original = out.read_bytes()
        (self.work / "primitives.json").write_text(
            json.dumps({"width": 80, "height": 80, "primitives": self.prims})
        )
        (self.work / "ocr_texts.json").write_text('{"texts":[]}')
        args = {"instance": 0, "choice": "A", "output_svg": "out.svg"}
        result = run_tool("cad_resolve_structure", self.cwd, args)
        self.assertTrue(result["ok"], result)
        self.assertNotEqual(out.read_bytes(), original)
        args["choice"] = "B"
        self.assertTrue(run_tool("cad_propagate_instance", self.cwd, args)["ok"])
        self.assertEqual(out.read_bytes(), original)
        cv2.imwrite(str(image), 255 - self.gray)
        self.assertFalse(run_tool("cad_propagate_instance", self.cwd, args)["ok"])

    def test_reject_regression_and_stale_cache(self):
        self.simulate()
        cv2.imwrite(str(self.cwd / "input/drawing.png"), self.gray)
        out = self.cwd / "out.svg"
        emit_svg_v4(80, 80, self.prims, [], out)
        original = out.read_bytes()
        path = self.work / "primitives.json"
        path.write_text(
            json.dumps({"width": 80, "height": 80, "primitives": self.prims})
        )
        (self.work / "ocr_texts.json").write_text('{"texts":[]}')
        args = {"family": "joist", "choice": "A", "output_svg": "out.svg"}
        scores = [
            {"strict_valid": True, "rendered_geo_4px": {"f1": n}} for n in [90, 87]
        ]
        with patch("cad_tools.verify_svg_v4", side_effect=scores):
            self.assertFalse(run_tool("cad_resolve_structure", self.cwd, args)["ok"])
        self.assertEqual(original, out.read_bytes())
        self.assertEqual(
            json.loads(path.read_text())["primitives"][0]["semantic"], "steel_beam"
        )
        path.write_text('{"primitives":[]}')
        self.assertIn(
            "changed", run_tool("cad_resolve_structure", self.cwd, args)["error"]
        )


class P1P2ReconstructionTests(unittest.TestCase):
    def test_stairs_1d_and_rotated(self):
        from cad_stairs import propose_stairs

        for ang_deg in (0.0, 15.0):
            H, W = 240, 260
            gray = np.full((H, W), 255, np.uint8)
            cx, cy = 130.0, 120.0
            rad = math.radians(ang_deg)
            ca, sa = math.cos(rad), math.sin(rad)

            def rot(x, y):
                return (cx + x * ca - y * sa, cy + x * sa + y * ca)

            def draw_seg(p1, p2, val=0, thick=2):
                a, b = rot(*p1), rot(*p2)
                cv2.line(gray, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), val, thick)
                return line(a, b, "wall" if val == 0 else "stairs")

            def _bbox_p(p):
                if p["type"] == "line":
                    p["bbox"] = [min(p["x1"], p["x2"]), min(p["y1"], p["y2"]), max(p["x1"], p["x2"]), max(p["y1"], p["y2"])]
                elif p["type"] == "arc":
                    cx_a, cy_a, ra = p["cx"], p["cy"], p["r"]
                    p["bbox"] = [cx_a - ra, cy_a - ra, cx_a + ra, cy_a + ra]
                elif p["type"] == "circle":
                    cx_a, cy_a, ra = p["cx"], p["cy"], p["r"]
                    p["bbox"] = [cx_a - ra, cy_a - ra, cx_a + ra, cy_a + ra]
                return p

            prims = []
            # Outer stairwell walls at x = -55 and +55; handrail twin box at x = -3, +3
            draw_seg((-55, -75), (-55, 75))
            draw_seg((55, -75), (55, 75))
            draw_seg((-3, -72), (-3, 72))
            draw_seg((3, -72), (3, 72))
            draw_seg((-3, -72), (3, -72))
            draw_seg((-3, 72), (3, 72))
            # 8 evenly spaced treads across left and right flights (seed box covers full stairwell)
            for idx, ty in enumerate(range(-49, 55, 14)):
                draw_seg((-54, ty), (-4, ty))
                draw_seg((4, ty), (54, ty))
                for sx_a, sx_b in ((-54, -4), (4, 54)):
                    a, b = rot(sx_a, ty), rot(sx_b, ty)
                    p = _bbox_p(line(a, b, "stairs"))
                    p["id"] = len(prims)
                    prims.append(p)
            # Walk-line in middle of left flight (-29) and right flight (+29)
            draw_seg((-29, -68), (-29, 68))
            draw_seg((29, -68), (29, 68))
            # Long reference line to supply dominant angle
            a0, b0 = rot(-100, -90), rot(100, -90)
            p0 = _bbox_p(line(a0, b0, "wall"))
            p0["id"] = len(prims)
            prims.append(p0)

            ink = cv2.erode(gray, np.ones((3, 3), np.uint8))
            props = propose_stairs(gray, ink, prims, None)
            self.assertEqual(len(props), 1, f"Expected 1 stair proposal at ang={ang_deg}")
            self.assertGreaterEqual(len(props[0].add), 14)

    def test_doors_orphan_and_hollow_leaf(self):
        from cad_blocks import arc
        from cad_doors import propose_doors

        gray = np.full((180, 180), 255, np.uint8)
        # Draw a thin orphan swing door at (40, 120), r=34 (quarter arc 0 -> -pi/2)
        cv2.ellipse(gray, (40, 120), (34, 34), 0, -90, 0, 0, 2)
        cv2.line(gray, (40, 120), (40, 86), 0, 2)
        a_orph = arc((40, 120), 34.0, -0.5 * math.pi, 0.5 * math.pi, "single_leaf_door")
        a_orph["id"] = 0
        l_unlab = line((40.0, 120.0), (40.0, 86.0), "")
        l_unlab["id"] = 1
        ink = cv2.erode(gray, np.ones((3, 3), np.uint8))
        props = propose_doors(gray, ink, [a_orph, l_unlab], None, enable_hollow=False, enable_dog=False)
        self.assertEqual(len(props), 1)
        self.assertEqual(props[0].kind, "door_orphan_label")
        self.assertEqual(props[0].labels.get(1), "single_leaf_door")

        # Now draw 4 wide (~3.5px dark band, 2px edge spacing) collapsed hollow door leaves
        gray2 = np.full((240, 420), 255, np.uint8)
        prims2 = []
        for idx, x0 in enumerate((60, 140, 220, 300)):
            cv2.ellipse(gray2, (x0, 150), (34, 34), 0, -90, 0, 0, 2)
            cv2.line(gray2, (x0 - 1, 114), (x0 - 1, 150), 0, 2)
            cv2.line(gray2, (x0 + 1, 114), (x0 + 1, 150), 0, 2)
            cv2.line(gray2, (x0 - 1, 114), (x0 + 1, 114), 0, 2)
            cv2.line(gray2, (x0 - 1, 150), (x0 + 1, 150), 0, 2)
            da = arc((x0, 150), 34.0, -0.5 * math.pi, 0.5 * math.pi, "single_leaf_door")
            da["bbox"] = [x0 - 34.0, 116.0, x0 + 34.0, 150.0]
            da["id"] = len(prims2)
            prims2.append(da)
            dl = line((float(x0), 114.0), (float(x0), 150.0), "single_leaf_door")
            dl["bbox"] = [float(x0), 114.0, float(x0), 150.0]
            dl["id"] = len(prims2)
            prims2.append(dl)
        ink2 = cv2.erode(gray2, np.ones((3, 3), np.uint8))
        props2 = propose_doors(gray2, ink2, prims2, None, enable_orphans=False, enable_dog=False)
        self.assertGreaterEqual(len(props2), 3)
        self.assertEqual(props2[0].kind, "door_hollow_leaf")
        self.assertGreaterEqual(len(props2[0].add), 3)

    def test_circles_stitch_and_tangent_prune(self):
        from cad_blocks import arc, circle
        from cad_circles import propose_circles

        gray = np.full((120, 120), 255, np.uint8)
        cv2.circle(gray, (60, 60), 20, 0, 1)
        ink = cv2.erode(gray, np.ones((3, 3), np.uint8))
        a1 = arc((60.0, 60.0), 20.0, 0.0, 1.8, "")
        a1["bbox"] = [40.0, 40.0, 80.0, 80.0]; a1["id"] = 0
        a2 = arc((60.0, 60.0), 20.0, 2.2, 1.8, "")
        a2["bbox"] = [40.0, 40.0, 80.0, 80.0]; a2["id"] = 1
        props = propose_circles(gray, ink, [a1, a2], None, enable_tangent_prune=False)
        self.assertEqual(len(props), 1)
        self.assertEqual(props[0].kind, "circle_stitch")
        self.assertAlmostEqual(props[0].add[0]["r"], 20.0, delta=1.5)

        # Verify tangent-rim stub is pruned while external crossing leader is preserved
        cv2.circle(gray, (60, 60), 20, 0, 2)
        c0 = circle(60.0, 60.0, 20.0, "annotation")
        c0["bbox"] = [40.0, 40.0, 80.0, 80.0]; c0["id"] = 0
        stub = line((40.0, 50.0), (40.0, 70.0), "")  # tangent at x=40=60-20
        stub["bbox"] = [40.0, 50.0, 40.0, 70.0]; stub["id"] = 1
        cv2.line(gray, (80, 60), (110, 60), 0, 2)
        leader = line((79.0, 60.0), (110.0, 60.0), "")
        leader["bbox"] = [79.0, 60.0, 110.0, 60.0]; leader["id"] = 2
        ink2 = cv2.erode(gray, np.ones((3, 3), np.uint8))
        props_p = propose_circles(gray, ink2, [c0, stub, leader], None, enable_recover=False)
        self.assertEqual(len(props_p), 1)
        self.assertIn(1, props_p[0].remove)
        self.assertNotIn(2, props_p[0].remove)

    def test_core_walls_split_and_consensus(self):
        from cad_blocks import circle
        from cad_structural_p2 import propose_core_walls
        from consensus_blocks import propose_consensus_blocks

        gray = np.full((120, 260), 255, np.uint8)
        cv2.line(gray, (20, 40), (220, 40), 0, 2)
        cv2.line(gray, (20, 54), (220, 54), 0, 2)
        cv2.line(gray, (40, 40), (40, 54), 0, 2)
        cv2.line(gray, (140, 40), (140, 54), 0, 2)
        ink = cv2.erode(gray, np.ones((3, 3), np.uint8))
        b1 = line((20.0, 40.0), (220.0, 40.0), "concrete_beam"); b1["bbox"] = [20.0, 40.0, 220.0, 40.0]; b1["id"] = 0
        b2 = line((20.0, 54.0), (220.0, 54.0), "concrete_beam"); b2["bbox"] = [20.0, 54.0, 220.0, 54.0]; b2["id"] = 1
        c1 = line((40.0, 40.0), (40.0, 54.0), "wall"); c1["bbox"] = [40.0, 40.0, 40.0, 54.0]; c1["id"] = 2
        c2 = line((140.0, 40.0), (140.0, 54.0), "wall"); c2["bbox"] = [140.0, 40.0, 140.0, 54.0]; c2["id"] = 3
        props = propose_core_walls(gray, ink, [b1, b2, c1, c2])
        self.assertEqual(len(props), 1)
        walls_added = [a for a in props[0].add if a["semantic"] == "wall"]
        beams_kept = [a for a in props[0].add if a["semantic"] == "concrete_beam"]
        self.assertEqual(len(walls_added), 2)
        self.assertEqual(len(beams_kept), 4)

        # Consensus smoke test on 3 clean basin fixtures with different crossing noise lines
        g_cons = np.full((140, 340), 255, np.uint8)
        prims_c = []
        for idx, cx_i in enumerate((50, 160, 270)):
            cv2.rectangle(g_cons, (cx_i - 14, 56), (cx_i + 14, 84), 0, 2)
            cv2.circle(g_cons, (cx_i, 70), 5, 0, 2)
            # Add different distraction line per instance; median suppresses all 3
            if idx == 0:
                cv2.line(g_cons, (cx_i - 22, 62), (cx_i + 22, 62), 0, 1)
            elif idx == 1:
                cv2.line(g_cons, (cx_i - 6, 42), (cx_i - 6, 98), 0, 1)
            else:
                cv2.line(g_cons, (cx_i - 22, 79), (cx_i + 22, 79), 0, 1)
            for p_seed in (
                line((cx_i - 14.0, 56.0), (cx_i + 14.0, 56.0), "sink"),
                line((cx_i + 14.0, 56.0), (cx_i + 14.0, 84.0), "sink"),
                line((cx_i - 14.0, 84.0), (cx_i + 14.0, 84.0), "sink"),
                line((cx_i - 14.0, 56.0), (cx_i - 14.0, 84.0), "sink"),
                circle(float(cx_i), 70.0, 5.0, "sink"),
            ):
                if p_seed["type"] == "line":
                    p_seed["bbox"] = [
                        min(p_seed["x1"], p_seed["x2"]),
                        min(p_seed["y1"], p_seed["y2"]),
                        max(p_seed["x1"], p_seed["x2"]),
                        max(p_seed["y1"], p_seed["y2"]),
                    ]
                else:
                    p_seed["bbox"] = [cx_i - 5.0, 65.0, cx_i + 5.0, 75.0]
                p_seed["id"] = len(prims_c)
                prims_c.append(p_seed)
        ink_c = cv2.erode(g_cons, np.ones((3, 3), np.uint8))
        cprops = propose_consensus_blocks(
            g_cons, ink_c, prims_c, None, {"drawing_type": "architectural", "envelope": [10, 10, 330, 130]}, target_classes={"sink"}
        )
        self.assertGreaterEqual(len(cprops), 2)
        self.assertGreaterEqual(len(cprops[0].add), 4)
        for p_add in cprops[0].add:
            if p_add["type"] == "line":
                self.assertLessEqual(float(p_add["length"]), 30.0)

