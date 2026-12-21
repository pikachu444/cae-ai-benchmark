"""Asymmetric analytic fields, both upstream paths, no optimizer."""

import unittest
import torch
from grid9 import train_bounds
from test_physics_v6 import (
    grids,
    GridFeaturesGroupIntraCommunication,
    grid_init,
    GridFeatures,
    physicsnemo_scatter,
)
from l2_core import fix_fig_axes

with physicsnemo_scatter():
    from physicsnemo.models.figconvnet.point_feature_grid_ops import (
        GridFeatureToPointInterp,
    )
    from physicsnemo.models.figconvnet.geometries import PointFeatures


class Grid(unittest.TestCase):
    def test_range(self):
        xyz = torch.tensor([[1.0, -2.0, 0.0], [11.0, 4.0, 1.0]])
        b = train_bounds([xyz[:1], xyz[1:]], "train")
        torch.testing.assert_close(
            torch.tensor(b["aabb_min"]), torch.tensor([0.5, -2.3, -0.05])
        )
        torch.testing.assert_close(
            torch.tensor(b["aabb_max"]), torch.tensor([11.5, 4.3, 1.05])
        )
        with self.assertRaises(ValueError):
            train_bounds([xyz], "val")

    def test_communication_switch(self):
        original = fix_fig_axes(GridFeaturesGroupIntraCommunication("sum"), True)
        after = fix_fig_axes(GridFeaturesGroupIntraCommunication("sum"))
        self.assertNotIn("forward", original.__dict__)
        with torch.no_grad():
            old = original(grids())[0]
        self.assertGreater((old.features - 2 * old.vertices).abs().max(), 1.0)
        for grid in after(grids()):
            torch.testing.assert_close(
                grid.features, 2 * grid.vertices, rtol=1e-5, atol=1e-5
            )

    def test_point(self):
        high = (7.0, 4.0, 9.0)
        low = (-2.0, 1.0, -5.0)
        old = fix_fig_axes(GridFeatureToPointInterp(high, low, False), True)
        self.assertNotIn("forward", old.__dict__)
        for b, n, c in ((1, 1, 1), (2, 3, 3)):
            grid = grid_init(high, low, (3, 4, 5))[None].repeat(b, 1, 1, 1, 1)
            vals = grid[..., :c].contiguous().requires_grad_()
            field = GridFeatures(grid, vals)
            q = (
                torch.tensor([[[1.0, 2.0, 3.0], [0.0, 3.0, -4.0], [4.0, 1.0, 5.0]]])[
                    :, :n
                ]
                .repeat(b, 1, 1)
                .requires_grad_()
            )
            pts = PointFeatures(q, torch.ones(b, n, 2))
            op = fix_fig_axes(GridFeatureToPointInterp(high, low, False))
            value = op(field, pts).features
            torch.testing.assert_close(value, q[..., :c], atol=2e-6, rtol=2e-6)
            grad = torch.autograd.grad(value.sum(), (vals, q))
            self.assertTrue(all(x.isfinite().all() and x.abs().max() > 0 for x in grad))
            cat = fix_fig_axes(GridFeatureToPointInterp(high, low, True))
            self.assertEqual(cat(field, pts).features.shape, (b, n, c + 2))

    def test_upstream_point_axis_and_rank(self):
        """Observe 2.3.0 before its own feature rank check, with no changes to sample values."""
        from unittest.mock import patch
        import torch.nn.functional as functional

        low, high = (-2.0, 1.0, -5.0), (7.0, 4.0, 9.0)
        vertices = grid_init(high, low, (3, 4, 5))[None]
        queries = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 3.0, -4.0], [4.0, 1.0, 5.0]]])
        points = PointFeatures(queries, torch.ones(1, 3, 1))
        original = fix_fig_axes(
            GridFeatureToPointInterp(high, low, False), upstream_axis=True
        )
        samples = []
        sample = functional.grid_sample

        def observe(*args, **kwargs):
            result = sample(*args, **kwargs)
            samples.append(result[:, :, 0, 0, :].transpose(1, 2))
            return result

        field = GridFeatures(vertices, vertices.clone())
        with patch.object(functional, "grid_sample", side_effect=observe):
            with self.assertRaisesRegex(
                ValueError, "Expected 3D features tensor, got 2D"
            ):
                original(field, points)
        lower = torch.tensor(low)
        extent = torch.tensor(high) - lower
        expected_swapped = lower + ((queries - lower) / extent).flip(-1) * extent
        self.assertEqual(len(samples), 1)
        torch.testing.assert_close(
            samples[0], expected_swapped, atol=2.0e-6, rtol=2.0e-6
        )
        self.assertGreater((samples[0] - queries).abs().max().item(), 1.0)
        fixed = fix_fig_axes(GridFeatureToPointInterp(high, low, False))
        value = fixed(GridFeatures(vertices, vertices.clone()), points).features
        torch.testing.assert_close(value, queries, atol=2.0e-6, rtol=2.0e-6)
