"""Exercise sample coverage, stopping and exact restarts on CPU."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from crashbench.cli import main
from crashbench.config import load_config
from crashbench.data import CrashDataset, FieldStats
from crashbench.models.registry import MODELS
from crashbench.train import trainer
from crashbench.train.batching import Batch, Queries, training_loss
from crashbench.train.engine import largest_fitting, learning_rate_factor, settings
from crashbench.train.losses import rollout_loss, weighted_mse
from crashbench.train.sampling import EpochSampler, coarse_frames, sample_count
from tests.fixtures import fixture_index
from tests.test_resume import Tiny


class BatchedTiny(Tiny):
    def forward(self, mesh, params, time):
        if isinstance(mesh, list):
            return [super(BatchedTiny, self).forward(m, p, t) for m, p, t in zip(mesh, params, time)]
        return super().forward(mesh, params, time)


class Drift(torch.nn.Module):
    """A constant rate makes the final forecast and its truncated gradient analytic."""

    def __init__(self, stats=None, **options):
        super().__init__()
        self.rate = torch.nn.Parameter(torch.tensor(0.2))

    def forward(self, mesh, params, time, *, previous, dt):
        if isinstance(mesh, list):
            return [self(m, p, t, previous=y, dt=d) for m, p, t, y, d in zip(mesh, params, time, previous, dt)]
        return {k: previous[k] + dt * self.rate for k in ("displacement", "von_mises", "plastic_strain")}


class ConvergenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = load_config("configs/train/kaggle_specialist.yaml")
        self.cfg.update(index=str(fixture_index()), batch_size=2, cache="ram", max_epochs=3)
        self.enterContext(patch.dict(MODELS, crashtral_s=BatchedTiny))
        self.clock = 0

        def loss(*args):
            self.clock += 1
            return training_loss(*args)

        self.enterContext(patch.object(trainer, "perf_counter", side_effect=lambda: self.clock))
        self.enterContext(patch.object(trainer, "training_loss", new=loss))

    def test_strict_best_is_distinct_from_patience_threshold(self):
        cfg = dict(self.cfg, patience=2, max_epochs=10, checkpoint_every_min=1 / 60)
        losses = iter([1.0, 0.995, 0.994])

        def validate(*args):
            self.clock += 10
            return {"loss": next(losses)}

        with patch.object(trainer, "evaluate", side_effect=validate):
            result = trainer.train(cfg, root=self.root)
        self.assertEqual(result["stopped_by"], "early_stopping")
        self.assertTrue(result["converged"])
        self.assertEqual((result["epochs"], result["steps"], result["samples"]), (3, 9, 15))
        self.assertEqual((result["seconds"], result["wall_time_s"]), (9, 39))
        self.assertEqual((result["best_epoch"], result["time_to_best_s"]), (3, 9))
        directory = self.root / cfg["name"]
        self.assertEqual(torch.load(directory / "best.pt", weights_only=True)["report"]["loss"], 0.994)
        info = json.loads((directory / "run.json").read_text())
        self.assertEqual((info["stopped_by"], info["samples_per_epoch"]), ("early_stopping", 5))
        self.assertEqual(info["lr"], cfg["lr"] * math.sqrt(2))
        self.assertEqual(info["train_runs"][0].split("/")[-1], "synthetic_train")
        logs = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([r["epoch_seconds"] for r in logs if "epoch_seconds" in r], [3, 3, 3])

    def test_resume_mid_epoch_exact_weights_and_schedule(self):
        cfg = dict(self.cfg, checkpoint_every_min=4 / 60)
        trainer.train(cfg, root=self.root / "full")
        count = 0
        loss = trainer.training_loss

        def interrupt(*args):
            nonlocal count
            if count == 4:
                raise KeyboardInterrupt
            count += 1
            return loss(*args)

        with patch.object(trainer, "training_loss", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            trainer.train(cfg, root=self.root / "partial")
        directory = self.root / "partial" / cfg["name"]
        mid = torch.load(directory / "last.pt", weights_only=True)
        self.assertEqual((mid["epochs"], mid["sampler"]["position"], mid["samples"]), (1, 2, 7))
        result = trainer.train(cfg, root=self.root / "partial", resume="auto")
        self.assertEqual((result["stopped_by"], result["steps"], result["samples"]), ("max_epochs", 9, 15))
        self.assertFalse(result["converged"])
        for filename in ("last.pt", "best.pt", "model.pt"):
            expected = torch.load(self.root / "full" / cfg["name"] / filename, weights_only=True)
            actual = torch.load(directory / filename, weights_only=True)
            torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
            if filename == "last.pt":
                self.assertEqual(actual["scheduler"], expected["scheduler"])
                self.assertEqual(actual["stale_validations"], expected["stale_validations"])

    def test_max_hours_mid_epoch_across_sessions(self):
        cfg = dict(self.cfg, max_hours=2 / 3600)
        loss = trainer.training_loss
        calls = 0

        def interrupt(*args):
            nonlocal calls
            if calls:
                raise KeyboardInterrupt
            calls += 1
            return loss(*args)

        with patch.object(trainer, "training_loss", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            trainer.train(cfg, root=self.root)
        result = trainer.train(cfg, root=self.root, resume="auto")
        self.assertEqual((result["stopped_by"], result["epochs"], result["seconds"]), ("max_hours", 0, 2))
        self.assertFalse(result["converged"])
        self.assertEqual(result["samples"], 4)
        self.assertIsNotNone(result["val_loss"])

    def test_cadence_and_plateau_across_interrupted_validation(self):
        cfg = dict(self.cfg, val_every_epochs=2, patience=1, max_epochs=8, frames_per_run_per_epoch=1)
        with patch.object(trainer, "evaluate", side_effect=[{"loss": 2.0}, KeyboardInterrupt]), \
                self.assertRaises(KeyboardInterrupt):
            trainer.train(cfg, root=self.root)
        with patch.object(trainer, "evaluate", return_value={"loss": 2.0}), \
                patch.object(trainer, "training_loss", side_effect=AssertionError("repeated step")):
            report = trainer.train(cfg, root=self.root, resume="auto")
        self.assertEqual((report["epochs"], report["best_epoch"], report["stopped_by"]), (4, 2, "early_stopping"))

    def test_kaggle_profiles_and_benchmark(self):
        for name, options in (("generalist", {}), ("transfer", dict(pair="E01_E05", stage="pretrain")),
                              ("transfer_full", dict(pair="E01_E05", stage="finetune", n=5)),
                              ("transfer_lora", dict(pair="E01_E05", stage="finetune", n=5))):
            cfg = load_config(f"configs/train/kaggle_{name}.yaml", **options)
            self.assertEqual((cfg["stop"], cfg["batch_size"], cfg["max_epochs"]), ("convergence", "auto", 300))
        with redirect_stdout(io.StringIO()) as stream:
            main(["bench", "--models", "crashtral_s", "--index", self.cfg["index"],
                  "--device", "cpu", "--batch-size", "2", "--steps", "2"])
        result = json.loads(stream.getvalue())
        self.assertEqual((result["batch_size"], result["steps"], result["peak_vram_MiB"]), (2, 2, None))
        self.assertGreater(result["samples_per_second"], 0)

    def test_epoch_plans_and_probe(self):
        plan = EpochSampler.create([5, 21], self.cfg, random.Random(4))
        first = plan.plan()
        self.assertEqual(len(first), 13)
        self.assertEqual(len(set(first)), 13)
        self.assertEqual(sorted(j for i, j in first if i == 0), list(range(5)))
        plan.consume(13)
        self.assertNotEqual(set(plan.plan()), set(first))
        all_frames = EpochSampler.create([5, 21], dict(self.cfg, frames_per_run_per_epoch="all"), random.Random(4))
        self.assertEqual(all_frames.size, 26)
        grouped = EpochSampler.create([5, 21], dict(self.cfg, same_run_batches=True), random.Random(4))
        batches = grouped.batches(4)
        self.assertEqual(len(batches), grouped.steps_per_epoch(4))
        self.assertEqual(sorted(map(len, batches)), [1, 4, 4, 4])
        self.assertTrue(all(len({i for i, _ in batch}) == 1 for batch in batches))
        self.assertEqual(coarse_frames(10, 4), [0, 4, 8, 9])
        self.assertEqual(sample_count(35, ar=True), 8)
        self.assertEqual(sample_count(35, ar=True, rollout_steps=4), 6)
        self.assertEqual(sample_count(5, ar=True), 1)
        for fits in (1, 2, 7, 16, 20):
            self.assertEqual(largest_fitting(20, lambda n: n <= fits), fits)
        with self.assertRaises(RuntimeError):
            largest_fitting(20, lambda n: False)
        schedule = [learning_rate_factor(i, 3, self.cfg) for i in range(10)]
        self.assertLess(schedule[0], schedule[1])
        self.assertEqual(max(schedule), 1.0)
        self.assertEqual(schedule[-1], 0.0)

    def test_batched_ar_loss_matches_independent_windows(self):
        data = CrashDataset(fixture_index())
        stats = FieldStats.fit(data)
        cfg = dict(self.cfg, model="meshgraphnet_ar", ar_frame_stride=1, rollout_steps=2)
        queries = Queries(data, cfg)
        batch = Batch([queries[0, 0], queries[0, 1]])
        reference = [rollout_loss(Drift(), s, stats, cfg["weights"], first_frame=start == 1)
                     for _, s, start in batch.items]
        torch.testing.assert_close(training_loss(Drift(), batch, stats, cfg), torch.stack(reference).mean())
        coarse = Queries(data, dict(cfg, ar_frame_stride=3))[0, 0][1]
        torch.testing.assert_close(coarse.time, data.times(0)[[0, 3, 4]])

    def test_ar_pushforward_uses_each_windows_final_step_and_gradient(self):
        data = CrashDataset(fixture_index())
        stats = FieldStats.fit(data)
        cfg = dict(self.cfg, model="meshgraphnet_ar", ar_frame_stride=1, ar_pushforward=True)
        self.assertEqual(cfg["rollout_steps"], 2)
        long = Queries(data, cfg)[0, 0]
        short = Queries(data, dict(cfg, ar_frame_stride=4))[0, 0]
        for items in ([long], [short, long]):
            model = Drift()
            actual = training_loss(model, Batch(items), stats, cfg)
            expected = []
            for _, sample, _ in items:
                t = sample.time
                seed_change = (t[-2] - t[0]) * model.rate.detach()
                final_change = (t[-1] - t[-2]) * model.rate
                y = stats.normalize(sample.targets)
                forecast = {k: v[0] + seed_change + final_change for k, v in y.items()}
                expected.append(weighted_mse(forecast, {k: v[-1] for k, v in y.items()}, cfg["weights"]))
            expected = torch.stack(expected).mean()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, model.rate),
                                       torch.autograd.grad(expected, model.rate))

    def test_ar_noise_perturbs_only_initial_normalized_fields(self):
        data = CrashDataset(fixture_index())
        stats = FieldStats.fit(data)
        cfg = dict(self.cfg, model="meshgraphnet_ar", ar_frame_stride=1, ar_noise_std=0.125)
        item = Queries(data, cfg)[0, 1]
        _, sample, _ = item
        y = stats.normalize(sample.targets)
        states = []

        def hold(mesh, params, time, *, previous, dt):
            states.append(previous)
            return {k: previous[k] for k in y}

        with patch("torch.randn_like", side_effect=torch.ones_like):
            training_loss(hold, Batch([item]), stats, cfg)
        self.assertEqual(len(states), 2)
        for state in states:
            for key in y:
                torch.testing.assert_close(state[key], y[key][1] + 0.125)
        velocity = (y["displacement"][1] - y["displacement"][0]) / (sample.time[1] - sample.time[0])
        torch.testing.assert_close(states[0]["velocity"], velocity)
        for key, value in (("ar_noise_std", -1), ("ar_noise_std", float("nan")), ("ar_pushforward", 1)):
            with self.assertRaisesRegex(ValueError, key):
                settings({**cfg, key: value})

    def test_ar_early_stopping_tracks_rollout_while_one_step_improves(self):
        cfg = dict(self.cfg, model="meshgraphnet_ar", patience=1, max_epochs=5)
        scores = [dict(loss=loss, rollout_loss=loss, one_step_loss=one) for loss, one in ((2, 1), (3, 0.5))]
        with patch.dict(MODELS, meshgraphnet_ar=Drift), patch.object(trainer, "evaluate", side_effect=scores):
            report = trainer.train(cfg, root=self.root)
        self.assertEqual((report["stopped_by"], report["epochs"], report["best_epoch"]), ("early_stopping", 2, 1))
        self.assertEqual((report["val_loss"], report["val_rollout_loss"], report["val_one_step_loss"]), (2, 2, 1))
        lines = (self.root / cfg["name"] / "metrics.jsonl").read_text().splitlines()
        rows = [row for row in map(json.loads, lines) if "stale_validations" in row]
        self.assertEqual([(r["val_rollout_loss"], r["val_one_step_loss"]) for r in rows], [(2, 1), (3, 0.5)])
