"""Verify the actual multipart pilot keywords without launching OpenCourant."""

import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sims import pilot
from sims.tests.test_generators import ROOT, fields, read_cards


def sets(blocks):
    return {int(fields(header)[0]): [int(n) for row in rows for n in fields(row) if n]
            for header, *rows in blocks}


class TestMultipart(unittest.TestCase):
    def test_e09_ood_gauges_and_clearance_extremes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            for gauge in (1.14, 1.86):
                for gap in (0.15, 0.45):
                    with self.subTest(gauge=gauge, gap=gap):
                        deck = pilot.EXAMPLES["E09"].generate(
                            dict(case_thickness=gauge, module_gap=gap, ood=True), folder)
                        meta = json.loads(deck.with_suffix(".json").read_text())
                        self.check_deck("E09", "mid", read_cards(deck), meta)

    def test_pilot_decks(self):
        (ROOT / "logs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "logs") as folder, \
                patch.object(pilot, "SIMS", Path(folder)):
            for code in ("E06", "E07", "E08", "E09", "E10"):
                for corner in ("low", "mid", "high"):
                    with self.subTest(code=code, corner=corner):
                        deck, meta, existing = pilot.case(pilot.EXAMPLES[code], corner)
                        self.assertFalse(existing)
                        self.assertEqual(deck.stem, meta["run_id"])
                        self.assertEqual(deck.parent.parent.parent.name, meta["example"])
                        self.check_deck(code, corner, read_cards(deck), meta)

    def check_deck(self, code, corner, cards, meta):
        nodes, = cards["*NODE"]
        self.assertEqual(len(nodes), meta["nodes"])
        # Starter adds a primary node per rigid body, including the tool.
        self.assertLess(len(nodes) + 1 + len(meta["connectors"]), 30_000)
        self.assertEqual([int(row[:8]) for row in nodes], list(range(1, len(nodes) + 1)))
        xyz = np.array([fields(row[8:], 16) for row in nodes])
        shells = np.array([fields(row, 8) for row in cards["*ELEMENT_SHELL"][0]], int)
        np.testing.assert_array_equal(shells[:, 0], np.arange(1, meta["elements"] + 1))
        pid, ids = shells[:, 1], shells[:, 2:] - 1
        np.testing.assert_array_equal(pid, meta["part_id"])
        np.testing.assert_array_equal(np.unique(ids), np.arange(len(nodes)))
        q = xyz[ids]
        edges = np.roll(q, -1, axis=1) - q
        lengths = np.linalg.norm(edges, axis=2)
        self.assertGreaterEqual(lengths.min(), 3 - 1e-7)
        self.assertLessEqual(lengths.max(), (6 if code == "E10" else 5) + 1e-7)
        normals = np.cross(edges, np.roll(edges, -1, axis=1))
        self.assertTrue(((normals * normals.mean(axis=1, keepdims=True)).sum(axis=2) > 0).all())

        parts = {part["id"]: part for part in meta["parts"]}
        self.assertEqual(len(parts), {"E06": 3, "E07": 5, "E08": 4, "E09": 6, "E10": 8}[code])
        self.assertCountEqual(parts, np.unique(pid))
        self.assertCountEqual(parts, meta["part_ids"])
        self.assertCountEqual(parts, [fields(row)[0] for _, row in cards["*PART"]])
        self.assertEqual({i for i, part in parts.items() if part["rigid"]}, {2})
        sections = {fields(row)[0]: (fields(row), fields(t))
                    for row, t in cards["*SECTION_SHELL"]}
        self.assertEqual(len(sections), len(parts))
        materials = {fields(block[0])[0] for block in cards["*MAT_PIECEWISE_LINEAR_PLASTICITY"]}
        rigid, = cards["*MAT_RIGID"]
        node_ids = {i: np.unique(ids[pid == i]) + 1 for i in parts}
        self.assertEqual(sum(map(len, node_ids.values())), len(nodes))
        p = meta["params"]
        for name, row in cards["*PART"]:
            i, sid, mid = fields(row)[:3]
            part = parts[i]
            self.assertEqual(part["name"], name)
            self.assertEqual(part["elements"], np.count_nonzero(pid == i))
            section, t = sections[sid]
            self.assertEqual((section[1], section[3]), (2, 5))
            np.testing.assert_allclose(t, part["thickness"])
            np.testing.assert_allclose(np.array(meta["thickness"])[pid == i], part["thickness"])
            if i == 2:
                self.assertEqual(mid, fields(rigid[0])[0])
            else:
                self.assertIn(mid, materials)
                self.assertEqual(part["material"], "DP590")
        self.check_contacts(cards, meta, set(parts) - {2})
        node_sets = sets(cards["*SET_NODE_LIST"])
        self.assertEqual(len(node_sets), len(cards["*SET_NODE_LIST"]))
        self.check_welds(code, cards, meta, node_ids, node_sets, xyz)

        tool = q[pid == 2]
        a, b, c, d = tool.transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(c - a, d - b), axis=1).sum() / 2
        mass = area * parts[2]["thickness"] * fields(rigid[0])[1]
        np.testing.assert_allclose(mass, p["mass"], rtol=.001)
        self.assertEqual(fields(rigid[1])[:3], [1, 4, 7])
        velocity, = cards["*INITIAL_VELOCITY"]
        self.assertCountEqual(node_sets[fields(velocity[0])[0]], node_ids[2])
        np.testing.assert_allclose(fields(velocity[1])[:3], [0, 0, -p["velocity"]])
        self.assertIn(meta["impactor_node"], node_ids[2])
        self.assertEqual(fields(cards["*DATABASE_HISTORY_NODE"][0][0])[0], meta["impactor_node"])
        points = {i: xyz[ns - 1] for i, ns in node_ids.items()}
        self.check_geometry(code, corner, p, parts, points)

    def check_contacts(self, cards, meta, deformable):
        p, definition = meta["params"], meta["contact"]
        self.assertEqual(definition["keyword"], "*CONTACT_AUTOMATIC_SINGLE_SURFACE")
        self.assertEqual(definition["friction"], p["friction"])
        contact, = cards["*CONTACT_AUTOMATIC_SINGLE_SURFACE"]
        np.testing.assert_allclose(fields(contact[1])[:2], [p["friction"]] * 2)
        sid, _, kind = fields(contact[0])[:3]
        if "wall_friction" in p:
            self.assertEqual(kind, 2)
            self.assertCountEqual(definition["parts"], deformable)
            self.assertCountEqual(definition["tool"]["targets"], deformable)
            self.assertEqual(definition["tool"]["friction"], p["wall_friction"])
            self.assertCountEqual(sets(cards["*SET_PART_LIST"])[sid], deformable)
            wall, = cards["*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"]
            self.assertEqual(fields(wall[0])[:4], [sid, 2, 2, 3])
            np.testing.assert_allclose(fields(wall[1])[:2], [p["wall_friction"]] * 2)
        else:
            self.assertEqual(kind, 5)
            self.assertCountEqual(definition["parts"], deformable | {2})
            self.assertNotIn("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", cards)

    def check_welds(self, code, cards, meta, node_ids, node_sets, xyz):
        spc, = cards["*BOUNDARY_SPC_SET"]
        unavailable = set(node_sets[fields(spc[0])[0]]) | set(node_ids[2])
        if code == "E10":
            fixed = set(node_sets[fields(spc[0])[0]])
            self.assertTrue(fixed.issubset(node_ids[8]))
            self.assertEqual(fields(spc[0])[2:8], [1] * 6)
            for cx in (-80, 80):
                rim = {nid for nid in node_ids[8]
                       if max(abs(xyz[nid-1, 0] - cx), abs(xyz[nid-1, 1])) == 20}
                self.assertEqual(len(rim), 32)
                self.assertTrue(rim.issubset(fixed))
        welds = cards["*CONSTRAINED_NODAL_RIGID_BODY"]
        links = {link["id"]: link for link in meta["connectors"]}
        self.assertEqual(len(links), len(meta["connectors"]))
        self.assertCountEqual(links, [fields(row)[0] for row, in welds])
        for row, in welds:
            wid, _, sid, _ = fields(row)[:4]
            a, b = node_sets[sid]
            self.assertEqual([a, b], links[wid]["nodes"])
            i, j = links[wid]["parts"]
            self.assertNotEqual(i, j)
            self.assertIn(a, node_ids[i])
            self.assertIn(b, node_ids[j])
            self.assertFalse(unavailable.intersection((a, b)))
            unavailable.update((a, b))
        pairs = {tuple(sorted(link["parts"])) for link in links.values()}
        if code == "E06":
            self.assertEqual(pairs, {(1, 3)})
            locations = xyz[[link["nodes"][0] - 1 for link in links.values()]]
            for side in (-1, 1):
                levels = np.sort(locations[side * locations[:, 0] > 0, 2])
                self.assertGreater(len(levels), 1)
                np.testing.assert_allclose(np.diff(levels), meta["params"]["weld_pitch"])
        if code in ("E07", "E10"):
            path = {(1, 3), (1, 4), (3, 5), (4, 5)}
            if code == "E10":
                path.update({(5, 6), (5, 7), (6, 8), (7, 8)})
            self.assertEqual(pairs, path)
        if code == "E09":
            self.assertEqual(pairs, {(3, 5), (3, 6), (4, 5), (4, 6)})

    def check_geometry(self, code, corner, p, parts, points):
        # Initial boxes separate along at least one axis. E09 has a nested
        # assembly, so check the tray floor and four walls from the inside.
        bounds = {i: (xyz.min(0), xyz.max(0)) for i, xyz in points.items()}
        for i, j in combinations(sorted(parts), 2):
            lo, hi = bounds[i]
            other_lo, other_hi = bounds[j]
            if code == "E09" and i == 1 and j != 2:
                clearance = min(*(other_lo - lo)[:2], *(hi - other_hi))
            elif code == "E08" and (i, j) == (3, 4):
                # The raised shoulders lie outside the hat's footprint.
                # Include one full row past each flange in the gap check.
                under = points[4][abs(points[4][:, 1]) <= hi[1] + 5]
                clearance = lo[2] - under[:, 2].max()
            else:
                clearance = np.maximum(lo - other_hi, other_lo - hi).max()
            minimum = (parts[i]["thickness"] + parts[j]["thickness"]) / 2
            self.assertGreaterEqual(clearance + 1e-7, minimum, f"Parts {i} and {j}")
        outer, tool = points[1], points[2]
        self.assertGreater(tool[:, 2].min(), outer[:, 2].max())
        if code == "E06":
            self.assertEqual(p["weld_pitch"], {"low": 20, "mid": 40, "high": 60}[corner])
        if code in ("E07", "E10"):
            left = max(outer[:, 0].min(), tool[:, 0].min())
            right = min(outer[:, 0].max(), tool[:, 0].max())
            overlap = (right - left) / np.ptp(outer[:, 0])
            if code == "E07":
                self.assertEqual(p["offset"], .4 if corner == "high" else 0)
                self.assertAlmostEqual(overlap, p["offset"] or 1)
            else:
                self.assertAlmostEqual(overlap, 1)
                self.assertAlmostEqual(p["velocity"] * 3.6, {"low": 35, "mid": 45.5, "high": 56}[corner])
                self.assertEqual(p["mass"], {"low": 120, "mid": 155, "high": 190}[corner])
                self.assertEqual(p["end_time"], 36.05)
                np.testing.assert_allclose(tool[:, :2].min(0), [-225, -225])
                np.testing.assert_allclose(tool[:, :2].max(0), [225, 225])
                self.assertEqual(p["run_id"], f"E10_rail_{corner}")
        if code == "E08":
            self.assertAlmostEqual(tool[:, 0].mean(), p["pole_x"])
            self.assertAlmostEqual(parts[3]["thickness"], p["beam_thickness"])
            gap = outer[:, 2].min() - points[4][points[4][:, 1] == 0, 2].max()
            self.assertAlmostEqual(gap - (parts[1]["thickness"] + parts[4]["thickness"]) / 2,
                                   p["panel_gap"])
        if code == "E09":
            self.assertAlmostEqual(parts[1]["thickness"], p["case_thickness"])
            self.assertAlmostEqual(tool[:, 0].mean(), p["impact_x"])
            self.assertEqual(outer[:, 2].min(), -60)
            for i in (3, 4):
                separation = outer[:, 2].max() - points[i][:, 2].max()
                self.assertAlmostEqual(separation - (p["case_thickness"] + parts[i]["thickness"])/2,
                                       12.0)
            gap = points[4][:, 0].min() - points[3][:, 0].max()
            self.assertAlmostEqual(gap - (parts[3]["thickness"] + parts[4]["thickness"]) / 2,
                                   p["module_gap"])
