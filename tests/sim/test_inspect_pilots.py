"""Check the geometry conventions used for pilot review."""

import unittest
from unittest.mock import Mock

import numpy as np

from crashbench.viz.inspection import _bearing, _part, _profile


class TestInspection(unittest.TestCase):
    def test_ignore_rigid_links_with_a_physical_part_id(self):
        grid = Mock()
        grid.cell_data = {"PART_ID": np.array([3, 3, 4]), "ELEMENT_ID": np.array([0, 22, 23])}
        _part(grid, 3)
        np.testing.assert_array_equal(grid.extract_cells.call_args.args[0], [False, True, False])

    def test_roller_gap_and_sliding_off(self):
        bounds = (4, 36, -50, 50, -33.25, -1.25)
        row = np.array([[19., 22., -1.], [23., 22., 3.]])
        self.assertEqual(_bearing(row, bounds, 1, 1.25), (3., 0.))
        # A lifted flange, a crossing below the roller crown and an end
        # withdrawn past the axis are three different observations.
        self.assertEqual(_bearing(row + [0, 0, 2], bounds, 1, 1.25), (3., 2.))
        self.assertEqual(_bearing(row - [0, 0, 2], bounds, 1, 1.25), (3., -2.))
        self.assertEqual(_bearing(row - [4, 0, 0], bounds, 1, 1.25), (-1., None))
        self.assertEqual(_bearing(row + [0, 40, 0], bounds, 1, 1.25), (3., None))

    def test_dent_follows_offset_axis(self):
        nodes = np.array([[30, 0, -9], [30, -25, -4], [55, 0, -6], [-20, 0, -1]])
        self.assertEqual(_profile(nodes, 30, 25), [9., 5., 1.])
        self.assertEqual(_profile(nodes[1:], 30, 25), [None, 5., 1.])
