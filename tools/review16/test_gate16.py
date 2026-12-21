"""Regression tests for the one-shot, held-out and cost constraints."""

import unittest
from gate16 import NEMO, RATES, pilot_jobs, assess, mains, rd, D, WAVES, catalog


def evidence(factor, scale=1.0):
    result = []
    for s in pilot_jobs(NEMO):
        e = s["ex"]
        q = rd(D / "baselines" / e / "verified.json")["scores"]["matched_mean"]
        result.append(
            dict(s, case_pct=factor * q, rate=s["rate"] * scale, matched_mean=q)
        )
    return result


class Access(unittest.TestCase):
    def test_roster(self):
        self.assertEqual(len(pilot_jobs(NEMO)), 15)
        self.assertEqual(len(pilot_jobs(NEMO, True)), 30)
        result = assess(evidence(0.97), NEMO)
        jobs = [
            j
            for w in WAVES
            for family in ("crash", "nemo")
            for j in mains(w, family, result)
        ]
        self.assertEqual(len(jobs), 102)
        self.assertEqual({j["id"] for j in jobs}, {"r16-" + s["id"] for s in catalog()})
        self.assertTrue(all(j["rate"] == RATES[j["model"]] for j in jobs))

    def test_one_failure(self):
        rows = evidence(0.85)
        m = rows[0]["model"]
        rows[0]["case_pct"] = rows[0]["matched_mean"] * 1.2
        r = assess(rows, NEMO)
        self.assertEqual([n for n in r if r[n]["search"]], [m])
        self.assertFalse(r[m]["passed"])
        for w in WAVES:
            self.assertNotIn(m, [s["model"] for s in mains(w, "nemo", r)])
            self.assertTrue(mains(w, "crash", r))

    def test_near_or_tied(self):
        for f in (1.0, 1.05):
            for v in assess(evidence(f), NEMO).values():
                self.assertFalse(v["search"] or v["passed"])

    def test_grid(self):
        results = evidence(1.25) + evidence(0.86, 0.5) + evidence(1.41, 2.0)
        r = assess(results, NEMO)
        for m, v in r.items():
            self.assertTrue(v["passed"])
            self.assertFalse(v["search"])
            self.assertEqual(v["rate"], RATES[m] / 2)
        with self.assertRaises((ValueError, AssertionError)):
            assess(results[:-1], NEMO)


if __name__ == "__main__":
    unittest.main(verbosity=2)
