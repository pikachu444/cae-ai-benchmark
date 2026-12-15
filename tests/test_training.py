import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from crashbench.data import CrashDataset, FieldStats
from tests.fixtures import fixture_index
from crashbench.train.common import load_config, select_device, weighted_mse
from crashbench.eval.evaluate import evaluate, evaluate_checkpoint
from crashbench.train.trainer import train


CONFIGS = Path("configs/train")


class TrainingTests(unittest.TestCase):
    def test_training_checkpoint_and_validation(self):
        cfg = load_config(CONFIGS / "specialist.yaml")
        cfg.update(index=str(fixture_index()), minutes=1e-7)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            result = train(cfg, "cpu", Path(tmp))
            directory = Path(tmp) / cfg["name"]
            self.assertEqual(result["steps"], 1)
            self.assertTrue(result["it_s"] > 0)
            self.assertIsNone(result["peak_vram_MiB"])
            logged = json.loads((directory / "metrics.jsonl").read_text().splitlines()[-1])
            report = evaluate_checkpoint(directory, "val", "cpu")
            self.assertAlmostEqual(logged["val_loss"], report["loss"], places=6)
            self.assertEqual([p["part_id"] for p in report["per_part"]], [1, 3])
            self.assertEqual(len(report["per_time"]), 4)
            self.assertAlmostEqual(report["per_time"][1]["time_ms"], 1.02)
            self.assertEqual(set(report["overall"]),
                             {"displacement_rmse_mm", "von_mises_rmse_GPa", "plastic_strain_rmse"})

    def test_physical_metrics_and_free_rollout(self):
        data = CrashDataset(fixture_index())
        stats = FieldStats.fit(data)
        cfg = load_config(CONFIGS / "specialist.yaml", "meshgraphnet_ar")
        calls = []

        class Constant(torch.nn.Module):
            def forward(self, mesh, params, t, *, previous, dt):
                calls.append(float(dt))
                return previous

        report = evaluate(Constant(), data, stats, cfg, torch.device("cpu"))
        torch.testing.assert_close(torch.tensor(calls), data.times(0).diff())
        # Returning the initial zero fields for every frame should give the
        # physical RMS of the full trajectory. Teacher forcing would fail this.
        y = data.sample(0, slice(1, None)).targets
        for name, key in (("displacement_rmse_mm", "displacement"),
                          ("von_mises_rmse_GPa", "von_mises"), ("plastic_strain_rmse", "plastic_strain")):
            self.assertAlmostEqual(report["overall"][name], float(y[key].square().mean().sqrt()), places=5)
        loss = weighted_mse({k: torch.zeros_like(v) for k, v in y.items()}, y,
                            dict(displacement=0, von_mises=2, plastic_strain=0))
        torch.testing.assert_close(loss, 2 * y["von_mises"].square().mean())

    def test_regimes(self):
        self.assertEqual(len(load_config(CONFIGS / "generalist.yaml")["examples"]), 10)
        for pair in ("E01_E05", "single_E06", "single_E07", "multi_E10"):
            path = CONFIGS / "transfer.yaml"
            source = load_config(path, pair=pair, stage="pretrain")
            for n in (5, 10, 20, 40, "all"):
                tune = load_config(path, pair=pair, stage="finetune", n=n)
                scratch = load_config(path, pair=pair, stage="scratch", n=n)
                self.assertEqual(tune["initialize"], source["name"])
                self.assertNotIn("initialize", scratch)
                self.assertNotIn(tune["examples"][0], source["examples"])
                for k in ("examples", "seed", "limit", "minutes"):
                    self.assertEqual(tune[k], scratch[k])

    def test_transfer_initializes_from_source_and_uses_target_stats(self):
        self.check_transfer("transfer_full.yaml")
        self.check_transfer("transfer_lora.yaml")

    def check_transfer(self, filename):
        path = CONFIGS / filename
        source = load_config(path, pair="E01_E05", stage="pretrain")
        target = load_config(path, pair="E01_E05", stage="finetune", n="all")
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            index = root / "index.csv"
            # Relabel the two different fixture meshes as independent source
            # and target training runs without changing the fixture index.
            with index.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["example", "run_id", "split"])
                for split, example in (("train", "E01_source"), ("val", "E05_target")):
                    run = CrashDataset(fixture_index(), split).runs[0]
                    shutil.copytree(run.path, root / example / run.path.name)
                    writer.writerow([example, run.run_id, "train"])
            for cfg in (source, target):
                cfg.update(index=str(index), minutes=1e-7)
                result = train(cfg, "cpu", root)
                self.assertIsNone(result["val_loss"])
            tuned = torch.load(root / target["name"] / "model.pt", weights_only=True)
            expected = FieldStats.fit(CrashDataset(index, examples=["E05"]))
            torch.testing.assert_close(tuned["stats"]["mean"], expected.mean)
            self.assertEqual(tuned["config"]["initialize"], source["name"])
            info = json.loads((root / target["name"] / "run.json").read_text())
            self.assertEqual(info["trainable_params"] < info["params"], filename == "transfer_lora.yaml")
            self.assertEqual(evaluate_checkpoint(root / target["name"], "train", "cpu")["runs"], 1)
            # A new FE row must not change the paired scratch population.
            with index.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(["E05_target", "later", "train"])
            scratch = load_config(path, pair="E01_E05", stage="scratch", n="all")
            scratch.update(index=str(index), minutes=1e-7)
            self.assertEqual(train(scratch, "cpu", root)["train_runs"], 1)

    @patch("crashbench.train.common.subprocess.check_output", return_value="4607\n")
    def test_low_vram_gate(self, _):
        with self.assertRaisesRegex(RuntimeError, "4608"):
            select_device("cuda")
