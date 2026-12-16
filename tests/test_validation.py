"""Cross-model validation clocks and free versus observed-seed forecasts."""
import unittest

import torch

from crashbench.data import CrashDataset, FieldStats
from crashbench.eval.evaluate import evaluate
from crashbench.train.common import load_config, weighted_mse
from tests.fixtures import fixture_index


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        index = fixture_index()
        cls.stats = FieldStats.fit(CrashDataset(index))
        cls.data = CrashDataset(index, "val")
        cls.cfg = load_config("configs/train/specialist.yaml")
        cls.cfg.update(stop="convergence", val_frame_stride_ms=0.75)
        cls.device = torch.device("cpu")

    def test_same_grid_and_normalization_for_rollout_and_direct_queries(self):
        # Holding the initial fields constant must give the same loss either way.
        data, stats = self.data, self.stats
        initial = stats.normalize(data.sample(0, 0).targets)
        calls = []

        class Hold(torch.nn.Module):
            def forward(self, mesh, params, time, *, previous=None, dt=None):
                if previous is None:
                    return initial
                calls.append((float(dt), previous["velocity"]))
                return previous

        direct = evaluate(Hold(), data, stats, self.cfg, self.device)
        cfg = dict(self.cfg, model="meshgraphnet_ar")
        ar = evaluate(Hold(), data, stats, cfg, self.device)
        indices = [0, 2, 3, 4]  # first frame at/after 0.75 and 1.5 ms, plus final
        for report in (direct, ar):
            self.assertEqual([row["frame"] for row in report["per_time"]], indices[1:])
        self.assertEqual(direct["loss"], ar["loss"])
        self.assertEqual(ar["loss"], ar["rollout_loss"])
        self.assertEqual(direct["overall"], ar["overall"])
        self.assertLess(ar["one_step_loss"], ar["loss"])
        targets = [stats.normalize(data.sample(0, j).targets) for j in indices]
        gaps = data.times(0)[indices].diff()
        # One shared initial prediction, then a free and a teacher-forced forecast.
        torch.testing.assert_close(torch.tensor([dt for dt, _ in calls]), gaps[[0, 1, 1, 2, 2]])
        for step, row in enumerate(ar["per_time"]):
            expected = weighted_mse(targets[step], targets[step + 1], cfg["weights"])
            self.assertAlmostEqual(row["one_step_loss"], expected.item())
            if step:
                change = targets[step]["displacement"] - targets[step - 1]["displacement"]
                velocity = change / gaps[step - 1]
                torch.testing.assert_close(calls[2 * step][1], velocity)

    def test_grid_deduplicates_and_test_keeps_all_noninitial_frames(self):
        initial = self.stats.normalize(self.data.sample(0, 0).targets)

        class Fixed(torch.nn.Module):
            def forward(self, mesh, params, time):
                return initial

        def frames(data, stride):
            cfg = dict(self.cfg, val_frame_stride_ms=stride)
            report = evaluate(Fixed(), data, self.stats, cfg, self.device)
            return [row["frame"] for row in report["per_time"]]

        self.assertEqual(frames(self.data, 0.1), [1, 2, 3, 4])
        self.assertEqual(frames(self.data, 2.0), [4])
        self.assertEqual(frames(self.data, 4.0), [4])
        with self.assertRaisesRegex(ValueError, "val_frame_stride_ms"):
            frames(self.data, 0)
        test = CrashDataset(fixture_index(), "val")
        test.split = "test"
        self.assertEqual(frames(test, 2.0), [1, 2, 3, 4])
