"""Exercise batch failure, resume and file-retention paths without a solver."""

from contextlib import redirect_stdout
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import zarr

from sims import batch, to_zarr


class TestBatch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.run = batch.read_plan(["E04"], limit=1)[0]
        self.sims = root / "sims"
        self.sims.mkdir()
        self.enterContext(patch.multiple(batch, SIMS=self.sims, DATA=root / "data"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_resource_checks_pause_and_recheck_without_spending_a_retry(self):
        with patch.object(batch, "free_disk", side_effect=[14.9, 15, 20, 20]), \
                patch.object(batch.psutil, "virtual_memory") as memory, \
                patch.object(batch.time, "sleep") as sleep, \
                patch.object(batch.pilot, "launch") as launch:
            memory.side_effect = [Mock(available=g * 1024**3) for g in (2, 1, 2, 2)]
            launch.side_effect = [{"blocked": "RAM check blocked launch"}, {"total_s": 10}]
            self.assertEqual(batch.launch(self.run, Path("unused"), 1), {"total_s": 10})
            self.assertEqual(launch.call_count, 2)
            self.assertEqual([c.args for c in sleep.call_args_list], [(60,)] * 3)
            self.assertEqual(len((self.sims / "batch.log").read_text().splitlines()), 3)

    def test_qc_rejection_cleans_animations_and_partial_store(self):
        run = self.run
        run.store.mkdir(parents=True)
        (run.store / "incomplete").touch()
        run.folder.mkdir(parents=True)
        (run.folder / "stale.out").touch()

        def launch(_, deck, __):
            self.assertFalse((run.folder / "stale.out").exists())
            self.assertFalse(run.store.exists())
            for suffix in ("A001", "A001.vtk", "_0001.out", "T01", "T01.csv"):
                (run.folder / (deck.stem + suffix)).touch()
            return {"starter_s": 1, "engine_s": 8}

        bad = dict(termination="normal", passed=False, energy_error=.06, reason="energy_error=0.06")
        with patch.object(batch, "launch", side_effect=launch) as runner, \
                patch.object(batch.pilot, "check_output", return_value=bad):
            stats = batch.process(run, 1.0)
        self.assertEqual(runner.call_count, 1)
        self.assertEqual(stats["status"], "failed")
        self.assertFalse(run.store.exists())
        self.assertFalse(list(run.folder.glob("*A001*")))
        self.assertIn(bad["reason"], (run.folder.parent.parent / "failed.csv").read_text())
        for suffix in (".k", ".json", "_0001.out", "T01", "T01.csv"):
            self.assertTrue((run.folder / (run.run_id + suffix)).is_file())

    def test_crash_retries_once_and_logs_only_terminal_failure(self):
        run = self.run
        with patch.object(batch, "launch", return_value={"error": "Engine failed", "total_s": 4}) as runner:
            stats = batch.process(run, 1)
        self.assertEqual(runner.call_count, 2)
        self.assertEqual((stats["status"], stats["solver_s"]), ("failed", 8))
        self.assertTrue((run.folder / "attempt_1" / "timing.json").is_file())
        with (run.folder.parent.parent / "failed.csv").open(newline="") as source:
            failure, = csv.DictReader(source)
        self.assertIn("Engine failed", failure["reason"])
        self.assertFalse(run.store.exists())

    def test_unverified_conversion_preserves_evidence_and_is_never_indexed(self):
        run = self.run

        def solve(*args):
            run.folder.mkdir(parents=True)
            return {"passed": True}

        def convert(folder, store, **kwargs):
            store.mkdir(parents=True)
            (folder / "frame.vtk").touch()

        with patch.object(batch, "solve", side_effect=solve), \
                patch.object(to_zarr, "convert", side_effect=convert), \
                patch.object(to_zarr, "verify", side_effect=ValueError("frame mismatch")):
            stats = batch.process(run, 1)
        self.assertEqual(stats["status"], "failed")
        self.assertFalse(run.store.exists())
        self.assertTrue((run.folder / "frame.vtk").is_file())
        self.assertIn("frame mismatch", stats["qc"])

    def test_reindex_and_resume_preserve_test_vtk_and_unconverted_native_frames(self):
        run = replace(self.run, split="test")
        run.folder.mkdir(parents=True)
        for suffix in ("A001", "A001.vtk", "A002", ".k"):
            (run.folder / (run.run_id + suffix)).touch()
        root = zarr.open_group(run.store, mode="w-", zarr_format=2)
        root.attrs.update(run_id=run.run_id, example=run.example, split="test", tags="",
                          nodes=4, elements=1, qc=dict(termination="normal", energy_error=.01))
        root.create_group("params").attrs.update(wall_time_s=9, mass=3)
        run.marker.touch()
        (run.store.parent / "partial.zarr").mkdir()
        with patch.object(batch, "solve") as runner:
            self.assertEqual(batch.process(run, 1)["status"], "skipped")
            self.assertEqual(batch.main(["--reindex"]), 0)
            runner.assert_not_called()
        self.assertFalse((run.folder / (run.run_id + "A001")).exists())
        for suffix in ("A001.vtk", "A002", ".k"):
            self.assertTrue((run.folder / (run.run_id + suffix)).is_file())
        with (batch.DATA / "index.csv").open(newline="") as source:
            row, = csv.DictReader(source)
        self.assertEqual(json.loads(row["params"]), {"mass": 3})
        self.assertEqual((row["run_id"], row["energy_error"]), (run.run_id, "0.01"))


class TestSelection(unittest.TestCase):
    def test_order_and_limit_are_applied_after_selection(self):
        self.assertEqual(len({run.example for run in batch.read_plan(limit=10)}), 10)
        self.assertIn("E10", [r.example[:3] for r in batch.read_plan(limit=2)])
        self.assertEqual([r.run_id for r in batch.read_plan(["E04", "E09"], limit=2)],
                         ["E04_0001", "E09_0001"])
        self.assertEqual([r.run_id for r in batch.read_plan(["E04", "E09"], "plan", 2)],
                         ["E04_0001", "E04_0002"])

    def test_dry_run_has_no_side_effects(self):
        with patch.object(batch, "reindex") as index, patch.object(batch, "execute") as execute, \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(batch.main(["--examples", "E04", "E09", "--limit", "2", "--dry-run"]), 0)
            self.assertIn("2 rows", output.getvalue())
            index.assert_not_called()
            execute.assert_not_called()
