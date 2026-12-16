"""HiDeNN compares physical displacement errors with equal weight per run."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from crashbench.data import CrashDataset, FieldStats
from crashbench.eval.evaluate import evaluate
from crashbench.eval.metrics import qoi_scale
from tests.fixtures.static import static_root


class StaticMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        cls.addClassCleanup(tmp.cleanup)
        root = static_root(Path(tmp.name), train=3)
        cls.stats = FieldStats.fit(CrashDataset(root, "train", ["E8"]))
        cls.test = CrashDataset(root, "test", ["E8"])
        cls.cfg = dict(model="crashtral_s", amp=False, weights=dict(displacement=1, von_mises=99))

    def test_per_run_ratios_and_signed_component_errors(self):
        expected = []
        predictions = []
        for i, delta in enumerate((0.125, -0.25)):
            sample = self.test[i]
            y = sample.targets["displacement"]
            prediction = y.clone()
            prediction[sample.mesh.qoi] += delta
            expected.append(abs(delta) / y.double().norm().item())
            predictions.append(self.stats.normalize({"displacement": prediction}))

        model = torch.nn.Module()
        with patch.object(model, "forward", side_effect=predictions) as forward:
            report = evaluate(model, self.test, self.stats, self.cfg, torch.device("cpu"))
        self.assertEqual(forward.call_count, 2)
        for i, call in enumerate(forward.call_args_list):
            torch.testing.assert_close(call.args[1], self.stats.normalize_params(self.test[i]))
            self.assertEqual(call.args[2].item(), 0)
        self.assertEqual(report["qoi_unit"], "um")
        self.assertEqual(report["overall"]["relative_l2_runs"], 2)
        self.assertAlmostEqual(report["overall"]["relative_l2_displacement"], sum(expected) / 2, places=5)
        self.assertAlmostEqual(report["overall"]["qoi_mae"], 187.5, places=4)
        for row, ratio, error in zip(report["per_run"], expected, (125, 250), strict=True):
            self.assertAlmostEqual(row["relative_l2_displacement"], ratio, places=5)
            self.assertAlmostEqual(row["qoi_absolute_error"], error, places=4)
            self.assertEqual((row["qoi_node"], row["qoi_component"]), self.test[0].mesh.qoi)

    def test_zero_reference_still_counts_for_absolute_error(self):
        sample = self.test[0]
        sample.targets["displacement"] = torch.zeros_like(sample.mesh.coords)
        out = self.stats.normalize({"displacement": torch.ones_like(sample.mesh.coords)})
        cfg = dict(self.cfg, data=dict(displacement_unit="m", qoi_unit="mm"))
        model = torch.nn.Module()
        with patch.object(model, "forward", return_value=out), patch.object(self.test, "sample", return_value=sample):
            report = evaluate(model, self.test, self.stats, cfg, torch.device("cpu"))
        self.assertIsNone(report["overall"]["relative_l2_displacement"])
        self.assertEqual(report["overall"]["relative_l2_runs"], 0)
        self.assertEqual(report["qoi_unit"], "mm")
        self.assertAlmostEqual(report["overall"]["qoi_mae"], 1000, places=3)
        self.assertEqual(qoi_scale("µm", "mm"), 0.001)
        with self.assertRaisesRegex(ValueError, "unknown displacement unit"):
            qoi_scale("mm", "unknown")
