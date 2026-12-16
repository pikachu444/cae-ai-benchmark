import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.laptop import watcher


class R1Tests(unittest.TestCase):
    def test_convergence_and_epoch_boundary(self):
        for reason in ("early_stopping", "Early Stop", "early-stop", "patience_exhausted"):
            with self.subTest(reason=reason):
                self.assertEqual(watcher.r1_action({}, reason, 14, True), "보고만 (15 미만)")
                self.assertEqual(watcher.r1_action({}, reason, 15, False), "건너뜀")
        self.assertEqual(watcher.r1_action({"converged": False}, "early_stopping", 20, True), "재개")
        self.assertEqual(watcher.r1_action({"converged": True}, "max_epochs", 20, False), "건너뜀")
        self.assertEqual(watcher.r1_action({}, "early_stopping", None, False), "판정 보류")
        self.assertEqual(watcher.r1_action({}, "-", None, False), "판정 보류")

    def test_limits(self):
        for reason in ("max_epochs", "epoch cap", "max_hours", "time_budget", "time_limit"):
            with self.subTest(reason=reason):
                self.assertEqual(watcher.r1_action({}, reason, 10, True), "재개")
                self.assertEqual(watcher.r1_action({}, reason, 10, False), "새로 학습")

    def test_preview_and_live_queue(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            runs = root / "runs"
            models = ["short", "complete", "resume", "fresh", "local"]
            rows = [
                dict(example="E01", model=model, epochs=epochs, stop_reason=reason)
                for model, epochs, reason in zip(models, [14, 15, 20, 30, 40],
                    ["patience", "early_stop", "max_epochs", "max_hours", "time_budget"])
            ]
            (root / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
            for model in ("resume", "local"):
                source = root / "E01" / model
                source.mkdir(parents=True)
                (source / "last.pt").write_bytes(b"r1")
            local = runs / "local_specialist_E01" / "last.pt"
            local.parent.mkdir(parents=True)
            local.write_bytes(b"newer")
            copied = runs / "resume_specialist_E01" / "last.pt"
            with patch.multiple(watcher, R1=root, RUNS=runs, R1_EXAMPLES=["E01"], HEAVY=models), \
                    patch.object(watcher, "log") as log:
                self.assertEqual([r.action for r in watcher.r1_decisions()],
                                 ["보고만 (15 미만)", "건너뜀", "재개", "새로 학습", "재개"])
                self.assertFalse(copied.exists())
                log.assert_not_called()
                self.assertEqual([name for name, _ in watcher.r1_steps()],
                                 ["r1_resume_E01", "r1_fresh_E01", "r1_local_E01"])
                self.assertEqual(copied.read_bytes(), b"r1")
                self.assertEqual(local.read_bytes(), b"newer")
                self.assertIn("short 보고만", str(log.call_args_list))
                self.assertIn("fresh no last.pt", str(log.call_args_list))
