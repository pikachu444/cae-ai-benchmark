"""Check the files handed to Starter, independently of the mesh builder."""

import importlib
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = (
    "E01_square_tube_axial",
    "E02_round_tube_oblique",
    "E03_hat_beam_3pt_bend",
    "E04_plate_ball_impact",
    "E05_tube_shape_variants",
)


def read_cards(deck):
    cards = defaultdict(list)
    for line in deck.read_text(encoding="ascii").splitlines():
        if not line.strip() or line.startswith("$"):
            continue
        if line.startswith("*"):
            block = []
            cards[line].append(block)
        else:
            block.append(line)
    return cards


def fields(line, width=10):
    return [float(line[i:i + width].strip() or 0) for i in range(0, len(line), width)]


class TestGenerators(unittest.TestCase):
    def test_aluminium_curve(self):
        from sims.generators.E01_square_tube_axial import generate

        (ROOT / "logs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            deck = generate({"material": "Al6061-T6", "run_id": "al_tube"}, folder)
            self.assertEqual(deck.stem, "al_tube")
            law = read_cards(deck)["*MAT_PIECEWISE_LINEAR_PLASTICITY"][0]
            np.testing.assert_allclose(fields(law[0])[1:4], [2.70e-6, 68.9, 0.33])
            self.assertAlmostEqual(fields(law[2])[0], 0)
            self.assertAlmostEqual(fields(law[3])[0], 0.276)
            for row in law[2:4]:
                self.assertTrue((np.diff(fields(row)) > 0).all())

    def test_pilot_corners(self):
        (ROOT / "logs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder:
            for name in EXAMPLES:
                module = importlib.import_module(f"sims.generators.{name}")
                for fraction in (0, 0.5, 1):
                    p = {k: lo + fraction * (hi - lo)
                         for k, (lo, hi) in module.PARAM_RANGES.items()}
                    with self.subTest(example=name, fraction=fraction):
                        self.check_deck(name, module.generate(p, Path(folder)))

    def test_inclined_wall_horizon_scales_with_gauge_and_bounds_the_ood_tail(self):
        from sims.generators import E02_round_tube_oblique as tube

        horizons = []
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            for thickness in (1.12, 1.4244281, 2.08):
                deck = tube.generate(dict(angle=8.3, thickness=thickness, ood=True), folder)
                end = fields(read_cards(deck)["*CONTROL_TERMINATION"][0][0])[0]
                params = json.loads(deck.with_suffix(".json").read_text())["params"]
                self.assertEqual(end, params["end_time"])
                horizons.append(end)
        self.assertGreater(horizons[0], horizons[1])
        self.assertGreater(horizons[1], horizons[2])
        self.assertGreaterEqual(horizons[2], 65.05)
        self.assertLessEqual(horizons[0], 81.05)

    def check_deck(self, name, deck):
        meta = json.loads(deck.with_suffix(".json").read_text(encoding="utf-8"))
        p = meta["params"]
        self.assertEqual(meta["run_id"], deck.stem)
        self.assertEqual(meta["example"], name)
        self.assertEqual(meta["connectors"], [])
        cards = read_cards(deck)
        nodes = cards["*NODE"][0]
        self.assertEqual(len(nodes), meta["nodes"])
        self.assertLess(len(nodes), 30_000)
        self.assertEqual([int(row[:8]) for row in nodes], list(range(1, len(nodes) + 1)))
        xyz = np.array([fields(row[8:56], 16) for row in nodes])
        self.assertTrue(np.isfinite(xyz).all())
        shells = np.array([fields(row, 8)[:6] for row in cards["*ELEMENT_SHELL"][0]], int)
        self.assertEqual(len(shells), meta["elements"])
        np.testing.assert_array_equal(shells[:, 0], np.arange(1, len(shells) + 1))
        part = shells[:, 1]
        np.testing.assert_array_equal(part, meta["part_id"])
        self.assertEqual(np.unique(part).tolist(), meta["part_ids"])
        np.testing.assert_allclose(meta["thickness"], np.where(part == 1, p["thickness"], 1.0))
        ids = shells[:, 2:] - 1
        np.testing.assert_array_equal(np.unique(ids), np.arange(len(nodes)))
        q = xyz[ids]
        area = 0.5 * np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)
        self.assertGreater(area.min(), 0)
        edges = np.roll(q, -1, axis=1) - q
        lengths = np.linalg.norm(edges, axis=2)
        self.assertGreaterEqual(lengths.min(), 3)
        self.assertLessEqual(lengths.max(), 5)
        normals = np.cross(edges, np.roll(edges, -1, axis=1))
        self.assertTrue(((normals * normals.mean(axis=1, keepdims=True)).sum(axis=2) > 0).all())
        section = fields(cards["*SECTION_SHELL"][0][0])
        self.assertEqual((section[1], section[3]), (2, 5))
        np.testing.assert_allclose(fields(cards["*SECTION_SHELL"][0][1]), p["thickness"])
        steel = fields(cards["*MAT_PIECEWISE_LINEAR_PLASTICITY"][0][0])
        np.testing.assert_allclose(steel[1:4], [7.85e-6, 210, 0.3])
        striker = cards["*MAT_RIGID"][0]
        rho = fields(striker[0])[1]
        np.testing.assert_allclose(rho * area[part == 2].sum(), p["mass"], rtol=0.001)
        self.assertEqual(fields(striker[1])[:3], [1, 4, 7])
        self.assertAlmostEqual(fields(cards["*INITIAL_VELOCITY"][0][1])[2], -p["velocity"])
        contact = cards["*CONTACT_AUTOMATIC_SINGLE_SURFACE"][0]
        self.assertAlmostEqual(fields(contact[1])[0], p["friction"])
        if name.startswith("E02"):
            self.assertEqual(fields(contact[0]), [1, 0, 3])
            wall, = cards["*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"]
            self.assertEqual(fields(wall[0]), [1, 2, 3, 3])
            self.assertEqual(fields(wall[1]), [0, 0])
            self.assertEqual(p["wall_friction"], 0)
            self.assertGreater(p["end_time"], 22.05)
        else:
            self.assertEqual(fields(contact[0]), [0, 0, 5])
            self.assertNotIn("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", cards)
        for keyword, dt in (("*DATABASE_BINARY_D3PLOT", 0.5), ("*DATABASE_GLSTAT", 0.05)):
            self.assertEqual(fields(cards[keyword][0][0])[0], dt)

        body_ids = np.unique(ids[part == 1])
        body = xyz[body_ids]
        tool = xyz[np.unique(ids[part == 2])]
        if name.startswith("E03"):
            self.assertEqual(np.unique(part).tolist(), [1, 2, 3, 4])
            self.assertNotIn("*BOUNDARY_SPC_SET", cards)
            for pid, side in ((3, -1), (4, 1)):
                self.assertEqual(fields(cards["*MAT_RIGID"][pid - 2][1])[:3], [1, 7, 7])
                support = xyz[np.unique(ids[part == pid])]
                self.assertAlmostEqual(support[:, 0].mean(), side * p["span"] / 2, places=4)
                self.assertLess(support[:, 2].max(), body[:, 2].min())
            self.assertGreater(tool[:, 2].min(), body[:, 2].max())
            return
        spc = fields(cards["*BOUNDARY_SPC_SET"][0][0])
        self.assertEqual(spc[2:8], [1] * 6)
        group = next(b for b in cards["*SET_NODE_LIST"] if fields(b[0])[0] == spc[0])
        fixed = {int(i) for row in group[1:] for i in fields(row) if i}
        if name.startswith("E04"):
            np.testing.assert_allclose(np.ptp(body, axis=0), [300, 300, 0])
            edge = np.max(np.abs(body[:, :2]), axis=1) == 150
            center = [p["offset"], 0, (tool[:, 2].max() + tool[:, 2].min()) / 2]
            np.testing.assert_allclose(np.linalg.norm(tool - center, axis=1), p["diameter"] / 2,
                                       atol=1e-5)
        else:
            edge = body[:, 2] == 0
            self.assertAlmostEqual(body[:, 2].max(), 200)
            width = 60 if name.startswith("E02") else 50
            np.testing.assert_allclose(np.ptp(body[edge], axis=0)[:2], width, atol=0.15)
            if name.startswith("E02"):
                from sims.generators.E02_round_tube_oblique import rim_travel_mm

                slope = np.ptp(tool[:, 2]) / np.ptp(tool[:, 0])
                self.assertAlmostEqual(np.degrees(np.arctan(slope)), p["angle"], places=5)
                # Reconstruct the lowest rim clearance from the written plane,
                # applying the shell offsets along its normal.
                normal = np.array([-slope, 0, 1]) / np.hypot(slope, 1)
                gap = (tool @ normal).min() - (body[edge] @ normal).max() - (1+p["thickness"])/2
                self.assertAlmostEqual(gap / normal[2], rim_travel_mm(p["angle"]), places=6)
                if p["angle"]:
                    self.assertGreater(tool[:, 0].max(), 230)
            if name.startswith("E05"):
                z = body[:, 2]
                nominal = 25 * (1 + (p["taper_ratio"] - 1) * z / 200)
                depth = nominal - np.max(np.abs(body[:, :2]), axis=1)
                self.assertAlmostEqual(200 - z[depth.argmax()], p["groove_position"], delta=2.01)
                self.assertAlmostEqual(depth.max(), p["groove_depth"], delta=p["groove_depth"] * 0.1)
        self.assertEqual(fixed, set(body_ids[edge] + 1))
