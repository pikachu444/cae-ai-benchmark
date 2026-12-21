"""CPU-only checks. No worker launch, real case loading or scheduler mutation."""
import math
import unittest
from types import SimpleNamespace

import torch
from score import metric, check_original, topology
from inputs import mask_of


class ScoreIntegrity(unittest.TestCase):
    def setUp(self):
        self.u = torch.tensor([[[3.0, 4, 0], [999, 888, 777]]])
        self.body = torch.tensor([True, False])

    def test_relative_l2_and_xyz_component_rmse(self):
        score = metric(self.u / 2, self.u, self.body)
        self.assertEqual(score["components"], 3)
        self.assertEqual(score["relative_pct"], 50)
        self.assertAlmostEqual(score["rmse_mm"], 2.5 / math.sqrt(3))

    def test_rigid_motion_is_excluded(self):
        predicted = self.u.clone()
        predicted[:, 1] = 0
        self.assertEqual(metric(predicted, self.u, self.body)["relative_pct"], 0)
        self.assertEqual(metric(self.u * 0, self.u, self.body)["relative_pct"], 100)

    def test_undefined_or_nonfinite_never_ranked(self):
        for bad in (torch.zeros_like(self.u), torch.full_like(self.u, float("nan"))):
            with self.assertRaises(FloatingPointError):
                metric(self.u, bad, self.body)
        with self.assertRaises(ValueError):
            metric(self.u[:, :1], self.u, self.body)

    def test_wrong_design_or_time_grid_fails(self):
        row = dict(id="demo", frames=1, components=3, ref_mm2=25,
                   sse_mm2=25, rel_pct=100, rmse_mm=5 / math.sqrt(3))
        results = dict(validation=[row], relative_pct=100, rmse_mm=row["rmse_mm"])
        cases = dict(demo=dict(frames=4, body=1, energy={1: 100, 4: 25}))
        check_original("E03", "meshgraphnet_ar", results, cases)
        with self.assertRaises(AssertionError):
            check_original("E03", "meshgraphnet", results, cases)
        row["id"] = "other"
        with self.assertRaises(AssertionError):
            check_original("E03", "meshgraphnet_ar", results, cases)

    def test_supports_and_impactor_are_all_excluded(self):
        mesh = SimpleNamespace(
            part_id=torch.tensor([1, 2, 3, 4]), material_id=torch.tensor([1, 3, 3, 3]),
            coords=torch.zeros(16, 3), shells=torch.arange(16).reshape(4, 4),
        )
        mask = mask_of(mesh, "E03")
        self.assertEqual(mask.tolist(), [True] * 4 + [False] * 12)
        before = topology({"mesh": mesh}, mask)
        mesh.shells[0] = torch.tensor([1, 0, 2, 3])
        self.assertNotEqual(before, topology({"mesh": mesh}, mask))
        mesh.material_id[3] = 1
        with self.assertRaises(AssertionError):
            mask_of(mesh, "E03")


if __name__ == "__main__":
    unittest.main()
