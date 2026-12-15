"""Initial shell-surface gap checks. No native runs."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sims.generators import EXAMPLES
from sims.generators.common import Model
from sims.generators.contact import check_initial_gaps


def rectangle(x, y, z):
    return [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]


class InitialGaps(unittest.TestCase):
    def test_gauges_and_tolerance_at_interior_of_large_face(self):
        quads = [(1, 1, 2, 3, 4), (3, 5, 6, 7, 8)]
        gauges = {1: 2, 3: 1}
        for z in (1.48, 1.5, 1.75):
            gaps = check_initial_gaps(rectangle(10, 10, 0) + rectangle(1, 1, z), quads, gauges)
            self.assertAlmostEqual(gaps[1, 3], z - 1.5)
        with self.assertRaisesRegex(ValueError, r"parts 1 and 3: gap -0.021 mm"):
            check_initial_gaps(rectangle(10, 10, 0) + rectangle(1, 1, 1.479), quads, gauges)

    def test_only_set_members_but_every_pair_in_the_set(self):
        nodes = sum((rectangle(1, 1, z) for z in (0, 0, 10, 12)), [])
        quads = [(i + 1, *range(4*i + 1, 4*i + 5)) for i in range(4)]
        self.assertEqual(check_initial_gaps(nodes, quads, {1: 1, 3: 1, 4: 1}),
                         {(1, 3): 9, (1, 4): 11, (3, 4): 1})
        with self.assertRaisesRegex(ValueError, "parts 3 and 4"):
            check_initial_gaps(nodes, quads, {1: 1, 3: 1, 4: 3.1})

    def test_crossed_strips_with_no_close_vertices(self):
        nodes = rectangle(10, 1, 0) + rectangle(1, 10, 0.8)
        with self.assertRaisesRegex(ValueError, r"gap -0.2 mm"):
            check_initial_gaps(nodes, [(1, 1, 2, 3, 4), (3, 5, 6, 7, 8)], {1: 1, 3: 1})

    def test_edge_pierces_face_away_from_endpoints_and_diagonal(self):
        nodes = rectangle(10, 10, 0) + [(5, -1, -4), (5, 1, -4), (5, 1, 4), (5, -1, 4)]
        with self.assertRaisesRegex(ValueError, "gap -1 mm"):
            check_initial_gaps(nodes, [(1, 1, 2, 3, 4), (3, 5, 6, 7, 8)], {1: 1, 3: 1})

    def test_all_assemblies_reject_bad_sections_before_writing(self):
        # Keep the actual meshes and welds, but assign oversized contact gauges.
        register = Model.part

        def oversized(model, pid, name, thickness):
            register(model, pid, name, thickness + 10)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder, \
                patch.object(Model, "part", oversized):
            for code in ("E06", "E07", "E08", "E09", "E10"):
                with self.subTest(code=code), self.assertRaisesRegex(ValueError, "Initial contact"):
                    EXAMPLES[code].generate({}, folder)
            self.assertEqual(list(Path(folder).iterdir()), [])
