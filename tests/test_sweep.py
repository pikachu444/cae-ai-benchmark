"""Exercise scheduling without creating a CUDA context or starting workers."""
from concurrent.futures import Future
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from crashbench.train import sweep


class InlinePool:
    def submit(self, function, *args, **kwargs):
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future


class SweepTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def status(self):
        with (self.root / "sweep_status.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_shared_calibration_cache_and_example_order(self):
        events = []

        def calibrate(cfg, device, *, steps, vram_target_gb):
            self.assertEqual((device, steps, vram_target_gb), ("cuda:1", 50, 6))
            events.append(("calibrate", cfg["examples"][0]))
            return dict(samples_per_second=123, batch_size=7)

        def train(cfg, device, root, **options):
            events.append(("train", cfg["examples"][0]))
            self.assertEqual((cfg["max_epochs"], cfg["patience"], cfg["min_delta_rel"]), (9, 3, 0.05))
            self.assertEqual(options["resume"], "auto")
            self.assertEqual(options["vram_target_gb"], 6)
            self.assertTrue(options["gpu_shared"])
            self.assertEqual(options["standalone_samples_per_second"], 123)
            self.assertEqual(options["calibrated_batch_size"], 7)
            return dict(stopped_by="early_stopping", epochs=5, best_epoch=2, wall_time_s=23,
                        samples_per_second=80, final_train_loss=0.8)

        self.enterContext(patch.object(sweep, "_pool", side_effect=lambda size: nullcontext(InlinePool())))
        gpu = self.enterContext(patch.object(sweep, "_gpu_name", return_value="T4"))
        self.enterContext(patch.object(sweep, "benchmark", side_effect=calibrate))
        self.enterContext(patch.object(sweep, "train", side_effect=train))
        args = ["specialist", "--device", "cuda:1", "--models", "crashtral_s", "crashtral_m",
                "--examples", "E01", "E05", "--max-epochs", "9", "--patience", "3", "--min-delta", "0.05",
                "--output-dir", str(self.root)]
        sweep.main(args)
        expected = [(action, example) for example in ("E01", "E05")
                    for action in ("calibrate", "calibrate", "train", "train")]
        self.assertEqual(events, expected)
        for row in self.status():
            self.assertEqual((row["gpu_shared"], row["standalone_samples_per_second"],
                              row["samples_per_second"], row["best_epoch"], row["final_train_loss"]),
                             ("True", "123", "80", "2", "0.8"))
        events.clear()
        sweep.main(args)
        self.assertEqual(events, [event for event in expected if event[0] == "train"])
        gpu.return_value = "other GPU"
        events.clear()
        sweep.main(args)
        self.assertEqual(events, expected)

    def test_finished_and_single_remaining_gpu_job(self):
        done = self.root / "done"
        done.mkdir()
        (done / "model.pt").touch()
        (done / "run.json").write_text(json.dumps(dict(stopped_by="max_hours", epochs=4,
                                                      gpu_shared=True, best_val_loss=2.5)), encoding="utf-8")
        cfg = dict(model="crashtral_s", name="done", examples=["E01"], max_steps=20)
        self.enterContext(patch.object(sweep, "_pool", return_value=nullcontext(InlinePool())))
        self.enterContext(patch.object(sweep, "_gpu_name", side_effect=AssertionError("unexpected GPU query")))
        train = self.enterContext(patch.object(sweep, "train", return_value={"stopped_by": "max_steps"}))
        sweep.specialist([cfg, dict(cfg, name="pending", model="crashtral_m")], self.root, "cuda")
        self.assertEqual(train.call_args.args[0]["max_steps"], 20)
        self.assertFalse(train.call_args.kwargs["gpu_shared"])
        self.assertEqual(train.call_args.kwargs["vram_target_gb"], 12)
        old, new = self.status()
        self.assertEqual((old["action"], old["stopped_by"], old["best_val_loss"]), ("skipped", "max_hours", "2.5"))
        self.assertEqual(new["stopped_by"], "max_steps")

    def test_failure_leaves_later_examples_pending(self):
        with patch.object(sweep, "train", side_effect=ValueError("missing data")), \
                self.assertRaisesRegex(ValueError, "missing data"):
            sweep.main(["specialist", "--models", "crashtral_s", "--examples", "E01", "E05",
                        "--output-dir", str(self.root)])
        failed, pending = self.status()
        self.assertEqual((failed["status"], failed["error"]), ("failed", "ValueError: missing data"))
        self.assertEqual(pending["status"], "pending")
