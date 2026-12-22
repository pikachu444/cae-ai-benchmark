import unittest
import torch
from profile29 import fit, train_ids
from injection29 import feature


class Profiles(unittest.TestCase):
    def test_center_and_population_variance(self):
        values = [torch.tensor([x, 0.0, 22.0]) for x in [1.0, 3.0]]
        profile = fit(values)
        self.assertEqual(profile["mask"], [True, False, False])
        self.assertAlmostEqual(profile["scale"][0], 1.0)
        self.assertTrue(
            torch.equal(feature(values[1], profile), torch.tensor([1.0, 0.0, 0.0]))
        )

    def test_disjoint_designs(self):
        split = dict(train=["a", "b"], val=["c"])
        self.assertEqual(train_ids(split, split), ["a", "b"])
        for invalid in [dict(split, val=["a"]), dict(split, train=["a", "a"])]:
            with self.assertRaises(AssertionError):
                train_ids(invalid, invalid)

    def test_reject_nonfinite_and_tiny(self):
        x = torch.tensor([0.0])
        with self.assertRaises(AssertionError):
            fit([x, x + float("nan")])
        self.assertEqual(fit([x, x + 1e-6])["mask"], [False])
