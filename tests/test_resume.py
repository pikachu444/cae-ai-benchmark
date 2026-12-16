"""Session boundaries must preserve sampler order, optimization and the total budget."""
import csv
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from crashbench.cli import main
from crashbench.config import load_config
from crashbench.data import CrashDataset
from crashbench.models.registry import MODELS
from crashbench.train import trainer
from crashbench.train.checkpoint import atomic_save
from crashbench.train.common import output_root, select_device
from tests.fixtures import EXAMPLE, fixture_index


PROFILE = "configs/train/kaggle_specialist.yaml"


class Tiny(torch.nn.Module):
    """Make every global RNG affect the update, alongside the frame sampler."""

    def __init__(self, stats, **options):
        super().__init__()
        self.values = torch.nn.Parameter(torch.randn(5))

    def forward(self, mesh, params, time):
        values = self.values * (time + 1)
        if self.training:
            values = torch.nn.functional.dropout(values, p=0.25) * (random.random() + np.random.rand())
        return dict(displacement=values[:3].expand_as(mesh.coords),
                    von_mises=values[3].expand_as(mesh.part_id),
                    plastic_strain=values[4].expand_as(mesh.part_id))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = fixture_index()
        self.cfg = load_config(PROFILE)
        self.cfg.update(index=str(self.index), max_steps=6, checkpoint_every_min=3 / 60)
        self.enterContext(patch.dict(MODELS, crashtral_s=Tiny, crashtral_m=Tiny))
        elapsed = 0
        loss, evaluate = trainer.training_loss, trainer.evaluate

        def timed_loss(*args):
            nonlocal elapsed
            elapsed += 1
            return loss(*args)

        def timed_eval(*args):
            nonlocal elapsed
            elapsed += 10  # Evaluation must not consume the optimization budget.
            return evaluate(*args)

        self.enterContext(patch.object(trainer, "perf_counter", side_effect=lambda: elapsed))
        self.enterContext(patch.object(trainer, "training_loss", new=timed_loss))
        self.enterContext(patch.object(trainer, "evaluate", new=timed_eval))
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        torch.use_deterministic_algorithms(True)

    def interrupt(self, cfg, root, steps):
        loss = trainer.training_loss
        calls = 0

        def stop(*args):
            nonlocal calls
            if calls == steps:
                raise KeyboardInterrupt
            calls += 1
            return loss(*args)

        with patch.object(trainer, "training_loss", side_effect=stop), self.assertRaises(KeyboardInterrupt):
            trainer.train(cfg, root=root)
        directory = root / cfg["name"]
        self.assertFalse((directory / "model.pt").exists())
        return directory / "last.pt"

    def test_exact_resume_and_finished_directory_protection(self):
        uninterrupted = self.root / "uninterrupted"
        restarted = self.root / "restarted"
        trainer.train(self.cfg, root=uninterrupted)
        last = self.interrupt(self.cfg, restarted, 3)
        mid = torch.load(last, weights_only=True)
        self.assertEqual((mid["steps"], mid["elapsed_s"], mid["scheduler"]["last_epoch"]), (3, 3, 3))
        self.assertIn("scaler", mid)
        self.assertIsNotNone(mid["best_val_loss"])
        with self.assertRaises(FileExistsError):
            trainer.train(self.cfg, root=restarted)
        with self.assertRaisesRegex(ValueError, "config hash mismatch"):
            trainer.train(dict(self.cfg, lr=0.5), root=restarted, resume="auto")
        result = trainer.train(self.cfg, root=restarted, resume="auto")
        self.assertEqual((result["steps"], result["seconds"]), (6, 6))
        for filename in ("last.pt", "model.pt"):
            expected = torch.load(uninterrupted / self.cfg["name"] / filename, weights_only=True)
            actual = torch.load(last.parent / filename, weights_only=True)
            for key in expected["model"]:
                self.assertTrue(torch.equal(expected["model"][key], actual["model"][key]), key)
        with self.assertRaises(FileExistsError):
            trainer.train(self.cfg, root=restarted, resume="auto", resume_force=True)

    def test_elapsed_time_across_sessions_and_explicit_frozen_snapshot(self):
        cfg = dict(self.cfg, minutes=5 / 60, max_steps=None, checkpoint_every_min=2 / 60)
        last = self.interrupt(cfg, self.root / "old", 2)
        frozen = self.root / "standalone.pt"
        shutil.copyfile(last, frozen)
        # A different checkpoint interval changes the hash. Even with force,
        # the first two seconds and optimizer updates must still count.
        result = trainer.train(dict(cfg, checkpoint_every_min=20), root=self.root / "new",
                               resume=frozen, resume_force=True)
        self.assertEqual((result["budget_s"], result["seconds"], result["steps"]), (5, 5, 5))
        self.assertEqual(torch.load(last, weights_only=True)["steps"], 2)

    def test_resume_during_final_validation_skips_completed_steps(self):
        cfg = dict(self.cfg, max_steps=2)
        with patch.object(trainer, "evaluate", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            trainer.train(cfg, root=self.root)
        directory = self.root / cfg["name"]
        last = torch.load(directory / "last.pt", weights_only=True)
        self.assertEqual(last["steps"], 2)
        self.assertTrue(last["pending_validation"])
        self.assertFalse((directory / "model.pt").exists())
        with patch.object(trainer, "training_loss", side_effect=AssertionError("repeated training")):
            result = trainer.train(cfg, root=self.root, resume="auto")
        self.assertEqual(result["steps"], 2)
        self.assertIsNotNone(result["val_loss"])
        self.assertFalse(torch.load(directory / "last.pt", weights_only=True)["pending_validation"])

    def test_cli_auto_resume_pins_original_population(self):
        index = self.root / "index.csv"
        shutil.copyfile(self.index, index)
        cfg = dict(self.cfg, index=str(index), data_root=str(self.index.parent),
                   checkpoint_every_min=20, max_steps=2)
        self.interrupt(cfg, self.root, 1)
        with index.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["new_store", EXAMPLE, "train"])
        with patch.object(trainer.FieldStats, "fit", side_effect=AssertionError("refitted stats")):
            main(["train", PROFILE, "--output-dir", str(self.root), "--data-root", str(self.index.parent),
                  "--index", str(index), "--resume", "auto", "--max-steps", "2"])
        directory = self.root / cfg["name"]
        self.assertEqual(json.loads((directory / "run.json").read_text())["train_runs"],
                         [f"{EXAMPLE}/synthetic_train"])
        self.assertTrue((directory / "model.pt").is_file())

    def test_selection_and_data_root_via_cli(self):
        data = self.root / "mounted"
        index = self.root / "separate.csv"
        with index.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["example", "run_id", "split", "plan_split", "path"])
            for split in ("train", "val", "test", "ood", "contact_study"):
                path = f"nested/{split}.zarr"
                if split != "ood":  # Any attempt to score OOD implicitly would fail.
                    src = CrashDataset(self.index, "val" if split == "val" else "train").runs[0].path
                    shutil.copytree(src, data / path)
                writer.writerow([EXAMPLE, split, split, "train" if split in ("val", "test") else split, path])
        self.assertEqual(len(CrashDataset(index, data_root=data)), 1)
        self.assertEqual(len(CrashDataset(index, data_root=data, include_contact_study=True)), 2)
        profile = self.root / "profile.yaml"
        shutil.copyfile("configs/train/defaults.yaml", self.root / "defaults.yaml")
        profile.write_text("regime: specialist\nexamples: [E01]\ndata: {include_contact_study: true}\n"
                           "checkpoint_every_min: 0.01\n", encoding="utf-8")
        candidates = []

        def evaluate(model, dataset, *args):
            candidates.append((dataset.split, model.values.detach().clone()))
            return dict(loss=len(candidates), split=dataset.split)

        with patch.object(trainer, "evaluate", side_effect=evaluate):
            self.assertEqual(main(["train", "--config", str(profile), "--data-root", str(data),
                                   "--index", str(index), "--output-dir", str(self.root), "--max-steps", "3",
                                   "--name", "selected", "--resume", "auto"]), 0)
        directory = self.root / "selected"
        self.assertEqual([split for split, _ in candidates], ["val", "val", "val", "test"])
        self.assertTrue(torch.equal(candidates[0][1], candidates[-1][1]))
        self.assertFalse(torch.equal(candidates[0][1], candidates[2][1]))
        self.assertEqual(torch.load(directory / "best.pt", weights_only=True)["step"], 1)
        self.assertEqual(json.loads((directory / "test.json").read_text())["loss"], 4)
        info = json.loads((directory / "run.json").read_text())
        self.assertEqual(info["train_runs"], [f"{EXAMPLE}/contact_study", f"{EXAMPLE}/train"])

    def test_atomic_save_keeps_previous_file_on_error(self):
        path = self.root / "last.pt"
        atomic_save({"steps": 2}, path)
        with patch("torch.save", side_effect=OSError("full")), self.assertRaises(OSError):
            atomic_save({"steps": 3}, path)
        self.assertEqual(torch.load(path, weights_only=True), {"steps": 2})
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_environment_paths_and_gpu_selection_without_cuda(self):
        with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": ""}):
            self.assertEqual(output_root({}), Path("/kaggle/working/runs"))
            self.assertEqual(output_root({"output_dir": "runs"}), Path("runs"))
            self.assertEqual(output_root({"output_dir": "runs"}, "override"), Path("override"))
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}), \
                patch("crashbench.train.common.subprocess.check_output", return_value="12000\n") as query, \
                patch("torch.cuda.set_device") as select, patch("torch.cuda.get_device_properties") as props, \
                patch("torch.cuda.set_per_process_memory_fraction") as limit:
            props.return_value.total_memory = 16 * 2**30
            self.assertEqual(str(select_device("cuda:1")), "cuda:1")
            self.assertIn("--id=1", query.call_args.args[0])
            select.assert_called_once_with(1)
            props.assert_called_once_with(1)
            self.assertEqual(limit.call_args.args[1], 1)

    def test_sweep_skips_and_resumes_even_with_stale_status(self):
        cfg = load_config(PROFILE)
        self.assertEqual((cfg["minutes"], cfg["checkpoint_every_min"]), (18, 20))
        cfg.update(index=str(self.index), minutes=2 / 60)
        self.interrupt(cfg, self.root, 1)
        args = ["sweep", "specialist", "--examples", "E01..E01", "--models", "crashtral_s", "crashtral_m",
                "--budget-min", str(2 / 60), "--index", str(self.index), "--output-dir", str(self.root)]
        self.assertEqual(main(args), 0)
        status = self.root / "sweep_status.csv"
        with status.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["action"] for r in rows], ["resumed", "started"])
        self.assertEqual([r["steps"] for r in rows], ["2", "2"])
        status.write_text("stale", encoding="utf-8")
        with patch("crashbench.train.sweep.train") as execute:
            main(args)
            execute.assert_not_called()
        with status.open(newline="") as stream:
            self.assertEqual([r["action"] for r in csv.DictReader(stream)], ["skipped", "skipped"])
