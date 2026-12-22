"""Read-only protocol checks, no scheduler, transfers or updates."""

import unittest
from unittest.mock import patch
from build24 import SUPPORTED, source
from lane24 import fits, acceptable, JOBS, CRASH, prior, baseline, ALL
import guard24


class Checks(unittest.TestCase):
    def test_order(self):
        self.assertEqual(
            SUPPORTED,
            ("lite-5M", "geotransolver", "figconvunet", "lite-29M", "meshgraphnet_ar"),
        )

    def test_partition(self):
        self.assertFalse(set(CRASH) & set(ALL))
        self.assertEqual(len(CRASH), 4)
        self.assertEqual(len(JOBS), 5)
        self.assertEqual(len({s["id"] for s in JOBS.values()}), 5)

    def test_model_rates(self):
        self.assertEqual(
            [JOBS[m]["rate"] for m in SUPPORTED],
            [0.0003, 0.00005, 0.0064, 0.0006, 0.000025],
        )

    def test_equal_settings(self):
        for s in JOBS.values():
            self.assertEqual(
                (s["ex"], s["seed"], s["updates"], s["batch"]), ("E08", 41, 8000, 1)
            )

    def test_memory_boundary(self):
        self.assertFalse(fits(1499999999, 1000000000))
        self.assertTrue(fits(1500000000, 1000000000))
        self.assertFalse(fits(1500000000, 0))

    def test_exact_baseline(self):
        b = baseline()
        self.assertEqual(b["zero"], 100)
        self.assertLess(b["matched_mean"], 20.9)
        self.assertFalse(acceptable(dict(b, case_pct=b["matched_mean"])))
        self.assertTrue(acceptable(dict(b, case_pct=b["matched_mean"] - 0.000001)))

    def test_verified_prior(self):
        self.assertEqual(prior()["step"], 200)

    def test_gpu_lock(self):
        s = source()
        self.assertIn("msvcrt.LK_NBLCK", s)
        self.assertIn("assert not work.exists()", s)
        self.assertIn("worker.lock", s)
        self.assertIn("if stopped(work)", s)

    def test_timed_ar(self):
        s = source()
        self.assertLess(
            s.index("adapt19.factory"), s.index("trial = runner16.materialize")
        )
        self.assertIn("lazy20.setup()", s)

    def test_schedule(self):
        s = source()
        self.assertIn('spec["updates"] == 8000', s)
        self.assertIn("1 if probe else 40", s)
        self.assertIn("stage", s)
        self.assertIn('record("measured"', s)
        self.assertIn("and len(trace) == 40", s)

    def test_stop_provenance(self):
        test = guard24.rd(guard24.CHECK)
        row = dict(
            kind="kernel", issued_unix=test["issued"], state="STOP", progress=None
        )
        with patch.object(guard24, "calls", return_value=[row]):
            self.assertEqual(guard24.proof()["kernel_read"], 0)
        with patch.object(
            guard24, "calls", return_value=[row, dict(row, issued_unix=1)]
        ):
            self.assertEqual(guard24.proof()["kernel_read"], 1)
        with patch.object(
            guard24, "calls", return_value=[row, dict(row, issued_unix=1, state="RUN")]
        ):
            self.assertRaises(AssertionError, guard24.proof)


if __name__ == "__main__":
    unittest.main()
