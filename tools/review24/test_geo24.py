"""Create fresh instances without any optimizer updates. Perturb exactly one factor per arm."""

import unittest
import torch
from geo24 import (
    ARMS,
    SCALES,
    configure,
    options,
    signature,
    rd,
    Shell16,
    data,
    baseline,
)


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def exercise(self, ex):
        p = rd(SCALES / (ex + ".json"))
        signatures = set()
        for arm in ARMS:
            spec = options(ex, arm)
            self.assertEqual(
                [spec[k] for k in ("rate", "updates", "seed", "batch")],
                [5e-5, 800, 41, 1],
            )
            t = Shell16(data(ex), spec, "cpu", {})
            h = signature(t.model)
            signatures.add(h)
            queries = configure(t, arm, p)
            self.assertRaises(AssertionError, configure, t, arm, p)
            self.assertEqual(signature(t.model), h)
            self.assertEqual([k for r, k in queries], [8, 32])
            self.assertEqual(
                [r for r, k in queries], p["radii"] if arm == "radii" else [0.05, 0.25]
            )
            a = t.case(t.meta["train"][0])
            inp = t.inputs(a)
            self.assertEqual(torch.equal(inp["design"], a["params"]), arm != "global_z")
            if arm == "global_z":
                self.assertFalse(
                    inp["design"][~torch.tensor(p["mask"])].count_nonzero()
                )
            self.assertTrue(torch.equal(inp["local"], a["route"]["shared"]))
            self.assertEqual(baseline(ex, t.meta["val"])["zero"], 100)
            self.assertEqual(
                t.model.net.radii, [0.05, 0.25]
            )  # Constructor metadata, dispatch goes through BQWarp
            self.assertEqual(t.opts[0].param_groups[0]["lr"], 5e-5)
        self.assertEqual(len(signatures), 1)

    def test_e03(self):
        self.exercise("E03")

    def test_e10(self):
        self.exercise("E10")

    def test_no_main(self):
        self.assertRaises(AssertionError, options, "E08", "control")


if __name__ == "__main__":
    unittest.main()
