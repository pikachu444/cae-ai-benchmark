"""No optimizer updates. Exercise the actual converted training examples and both signed seeds."""

import unittest
from injection29 import attach, feature, schedule
import torch


class Attach(unittest.TestCase):
    def test_preserve_local(self):
        class Trial:
            def case(self, rid):
                return original

        x = torch.tensor([3.0, 50.0])
        original = dict(params=x, ar=dict(design=x, time=2), local=torch.tensor([1.0]))
        profile = dict(center=[1.0, 50.0], scale=[1.0, 0.0], mask=[True, False])
        t = Trial()
        attach(t, profile, "global_z")
        for r in [t.case("1"), t.case("1")]:
            self.assertTrue(torch.allclose(r["params"], torch.tensor([2.0, 0.0])))
            self.assertIs(r["params"], r["ar"]["design"])
            self.assertEqual(r["ar"]["time"], 2)
            self.assertIs(r["local"], original["local"])
        self.assertTrue(torch.equal(x, torch.tensor([3.0, 50.0])))

    def test_shape(self):
        with self.assertRaises(AssertionError):
            feature(torch.ones(3), dict(center=[0], scale=[1], mask=[True]))

    def test_order(self):
        self.assertNotEqual(
            schedule(list(range(4)), 41, 800), schedule(list(range(4)), 42, 800)
        )
        self.assertEqual(
            schedule(list(range(4)), 42, 800), schedule(list(range(4)), 42, 800)
        )
