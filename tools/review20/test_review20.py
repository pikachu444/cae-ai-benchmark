"""Regression tests. No new CAE optimization, GPU or remote submission."""

from pathlib import Path
from types import SimpleNamespace
import random
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify20 import D, POLICY, all_results, decide, checkval, rd, verify
from worker20 import Meter, restore, snapshot
import probe20


class TestEligibility(unittest.TestCase):
    def test_exact_rss_limit(self):
        self.assertTrue(decide(10**9, 1, 1)["eligible"])
        self.assertFalse(decide(10**9 + 1, 1, 1)["eligible"])

    def test_error_rejects_otherwise_small_job(self):
        self.assertTrue(decide(999999999, 21, 20)["eligible"])
        self.assertFalse(decide(512000000, 21.001, 20)["eligible"])

    def test_nonfinite_and_zero(self):
        for bad in [float("nan"), float("inf"), 0, -1]:
            with self.assertRaises(AssertionError):
                decide(1, bad, 1)

    def test_transolver_identity(self):
        self.assertTrue(verify("transolver", 0)["compatible"])

    def test_mgn_identity(self):
        self.assertTrue(verify("meshgraphnet", 1)["compatible"])

    def test_lite_identity(self):
        self.assertTrue(verify("lite-5M", 2)["compatible"])

    def test_sequential_and_no_eligible_jobs(self):
        self.assertEqual([r["eligible"] for r in all_results()], [False] * 3)

    def test_reject_changed_validation_order(self):
        rows = rd(D / "meshgraphnet/result.json")["validation"]
        with self.assertRaises(AssertionError):
            checkval(rows, [r["id"] for r in reversed(rows)])

    def test_reject_wrong_metric(self):
        rows = rd(D / "meshgraphnet/result.json")["validation"]
        rows[-1]["rmse_mm"] += 1
        with self.assertRaises(AssertionError):
            checkval(rows, [r["id"] for r in rows])


class TestControl(unittest.TestCase):
    def test_low_memory_latches_till_checkpoint(self):
        low = POLICY["low_water_bytes"]
        with (
            tempfile.TemporaryDirectory() as d,
            patch("worker20.psutil.virtual_memory") as free,
        ):
            free.return_value.available = low
            m = Meter(Path(d))
            self.assertIsNone(m.reason())
            free.return_value.available = low - 1
            self.assertEqual(m.reason(), "pause")
            free.return_value.available = 2 * low
            self.assertEqual(m.reason(), "pause")

    def test_stop_wins_over_pause(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("worker20.psutil.virtual_memory") as free,
        ):
            free.return_value.available = 1
            work = Path(d)
            meter = Meter(work)
            (work / "STOP").touch()
            self.assertEqual(meter.reason(), "stop")
            with self.assertRaises(SystemExit) as caught:
                probe20.wait(work)
            self.assertEqual(caught.exception.code, 76)

    def test_wait_for_recovery(self):
        resume = POLICY["resume_bytes"]
        with (
            tempfile.TemporaryDirectory() as d,
            patch("probe20.psutil.virtual_memory") as free,
            patch("probe20.time.sleep") as sleep,
        ):
            free.side_effect = [
                SimpleNamespace(available=b) for b in [resume - 1, resume]
            ]
            probe20.wait(Path(d))
            sleep.assert_called_once_with(3)

    def test_checkpoint_roundtrip_on_cpu_with_cuda_rng_stand_in(self):
        import torch

        class TestRNG:
            def __init__(self):
                self.state = torch.arange(5)

            def get_rng_state(self):
                return self.state

            def set_rng_state(self, x):
                self.state = x

            def synchronize(self):
                pass

        lib = SimpleNamespace(
            save=torch.save,
            load=torch.load,
            cuda=TestRNG(),
            get_rng_state=torch.get_rng_state,
            set_rng_state=torch.set_rng_state,
        )

        def new():
            weights = torch.nn.Linear(2, 2)
            opt = torch.optim.Adam(weights.parameters(), lr=1e-4)
            return SimpleNamespace(
                model=weights,
                opts=[opt],
                schedules=[torch.optim.lr_scheduler.CosineAnnealingLR(opt, 8000)],
                order=random.Random(41),
                aug=random.Random(141),
                pool=[("case", 1)],
                samples=1,
                supervised=16,
            )

        with tempfile.TemporaryDirectory() as d:
            trial = new()
            for p in trial.model.parameters():
                p.grad = torch.full_like(p, 0.25)
            trial.opts[0].step()
            trial.schedules[0].step()
            trial.order.random()
            trial.aug.random()
            path = Path(d) / "checkpoint.pt"
            snapshot(lib, trial, 1, [0.4], 0.1, path, "key")
            expected = torch.randn(4)
            resumed = new()
            lib.cuda.state = None
            with self.assertRaises(AssertionError):
                restore(lib, resumed, path, "bad")
            self.assertEqual(restore(lib, resumed, path, "key"), (1, [0.4], 0.1))
            torch.testing.assert_close(expected, torch.randn(4), rtol=0, atol=0)
            torch.testing.assert_close(lib.cuda.state, torch.arange(5))
            torch.testing.assert_close(
                resumed.model.state_dict(), trial.model.state_dict()
            )
            torch.testing.assert_close(
                resumed.opts[0].state_dict(), trial.opts[0].state_dict()
            )
            self.assertEqual(
                resumed.schedules[0].state_dict(), trial.schedules[0].state_dict()
            )
            self.assertEqual(resumed.order.random(), trial.order.random())
            self.assertEqual(resumed.aug.random(), trial.aug.random())
            self.assertEqual(resumed.pool, trial.pool)


if __name__ == "__main__":
    unittest.main(verbosity=2)
