"""Offline checks only. No network, solver, optimizer or queue starts."""

import unittest

from compare import historical
from decide import extend, select, verdict
from gate16 import EX, NEMO, PILOT, RATES, WAVES, D, R, mains, read_scores

from context import rd, sha


def samples(a, b, c):
    return dict(zip(EX, (a, b, c), strict=True))


class Rules(unittest.TestCase):
    ref = samples(20, 53, 27)
    old = samples(30, 60, 30)
    new = samples(40, 40, 20)

    def test_e03_only_in_a(self):
        self.assertTrue(verdict(self.new, self.ref, self.old, self.new)["passed"])
        self.assertFalse(
            verdict(self.new, self.ref, self.old, samples(90, 40, 20))["a"]
        )

    def test_unchanged_is_not_better(self):
        self.assertFalse(verdict(self.new, self.ref, self.new, self.new)["passed"])
        for q in [samples(25, 53, 26), samples(25, 45, 27)]:
            r = verdict(q, self.ref, self.old, self.new)
            self.assertTrue(r["a"])
            self.assertFalse(r["b"] or r["passed"])

    def test_unmatched_is_held(self):
        r = verdict(self.new, self.ref, {}, {})
        self.assertIsNone(r["a"])
        self.assertFalse(r["passed"])

    def test_nonfinite_is_refused(self):
        with self.assertRaises(AssertionError):
            select({0.1: samples(2, float("nan"), 4)})

    def test_arithmetic_not_geometric(self):
        self.assertEqual(select({0.1: samples(1, 2, 90), 0.2: samples(8, 9, 10)}), 0.2)
        self.assertEqual(select({0.2: self.old, 0.1: self.old}), 0.1)

    def test_one_step_outward(self):
        for m in NEMO:
            base = RATES[m]
            for k, answer in [(0.5, base / 4), (1, None), (2, base * 4)]:
                values = {
                    base * t: self.new if t == k else self.old for t in (0.5, 1, 2)
                }
                self.assertEqual(extend(m, values), answer)
                with self.assertRaises(AssertionError):
                    extend(m, {**values, base * 4: self.new})

    def test_no_unqualified_main(self):
        decision = {m: dict(passed=m == "meshgraphnet_ar", rate=RATES[m]) for m in NEMO}
        jobs = [s for w in WAVES for s in mains(w, "nemo", decision)]
        self.assertEqual(len(jobs), 12)
        self.assertTrue(
            all(j["model"] == "meshgraphnet_ar" and j["updates"] == 8000 for j in jobs)
        )

    def test_real_paired_grid(self):
        grid = historical()
        self.assertEqual(len(grid), 84)
        for model in NEMO:
            for ex in EX:
                for factor in (0.5, 1, 2):
                    self.assertIn((model, RATES[model] * factor, ex), grid)
        self.assertNotIn(("meshgraphnet", RATES["meshgraphnet"] * 4, "E10"), grid)
        pilots = read_scores(PILOT)
        self.assertEqual(len(pilots), 15)
        self.assertTrue(all(int(r["updates"]) == 800 for r in pilots))

    def test_frozen_evidence(self):
        self.assertEqual(
            sha(R / PILOT / "scored.csv"), rd(R / PILOT / "verified.json")["scored"]
        )
        self.assertEqual(
            [rd(D / "baselines" / e / "verified.json")["val"] for e in EX], [15, 12, 7]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
