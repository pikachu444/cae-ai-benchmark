"""Exercise batch failure, resume and file-retention paths without a solver."""

from contextlib import redirect_stdout
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import zarr

from crashbench.cli import main
from crashbench.sims import pipeline as batch, batch as scheduler
from crashbench.data import zarr_io as to_zarr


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

    def test_current_failure_skips_without_erasing_evidence_or_counting_toward_eta(self):
        run = self.run
        run.folder.mkdir(parents=True)
        evidence = run.folder / "frame.vtk"
        evidence.touch()
        batch.qc.log_failure(run.folder.parent.parent, run.run_id, dict(passed=False, reason="bad"))
        (self.sims / "pilot_summary.csv").write_text("example,passed,total_s\n")
        selection = ["--examples", "E04", "--limit", "1"]
        with patch.object(batch, "read_plan", return_value=[run]), \
                patch.object(batch, "solve") as solve, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(scheduler.main([*selection, "--dry-run"]), 0)
            self.assertIn(f"skip {run.run_id}", output.getvalue())
            self.assertFalse((self.sims / "batch_progress.csv").exists())
            with self.assertLogs(scheduler.logger, level="INFO") as messages:
                self.assertEqual(scheduler.main(selection), 0)
            self.assertIn("for 0 runs", messages.output[0])
            solve.assert_not_called()
        with (self.sims / "batch_progress.csv").open(newline="") as source:
            row, = csv.DictReader(source)
        self.assertEqual(row["status"], "skipped")
        self.assertIn(batch.qc.RULE_VERSION, row["qc"])
        self.assertTrue(evidence.is_file())

    def test_resume_retries_unversioned_and_superseded_failures(self):
        run = self.run
        log = self.sims / run.example / "failed.csv"
        log.parent.mkdir()
        for entries in (f"run_id,reason\n{run.run_id},bad\n",
                        f"run_id,rule_version\n{run.run_id},{batch.qc.RULE_VERSION}\n"
                        f"{run.run_id},obsolete\n"):
            log.write_text(entries)
            with self.subTest(entries=entries), \
                    patch.object(batch, "solve", return_value={"passed": True}) as solve, \
                    patch.object(batch, "convert_verified", return_value={"zarr_MB": 1}):
                self.assertEqual(batch.process(run, 1)["status"], "ok")
                solve.assert_called_once()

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
        batch.qc.log_failure(run.folder.parent.parent, run.run_id, dict(passed=False, reason="old"))
        (run.store.parent / "partial.zarr").mkdir()
        with patch.object(batch, "solve") as runner:
            stats = batch.process(run, 1)
            self.assertEqual((stats["status"], stats["qc"]), ("skipped", "verified"))
            self.assertEqual(scheduler.main(["--reindex"]), 0)
            runner.assert_not_called()
        self.assertFalse((run.folder / (run.run_id + "A001")).exists())
        for suffix in ("A001.vtk", "A002", ".k"):
            self.assertTrue((run.folder / (run.run_id + suffix)).is_file())
        with (batch.DATA / "index.csv").open(newline="") as source:
            row, = csv.DictReader(source)
        self.assertEqual(json.loads(row["params"]), {"mass": 3})
        self.assertEqual((row["run_id"], row["energy_error"]), (run.run_id, "0.01"))
        self.assertEqual((row["split"], row["plan_split"]), ("test", "test"))
        self.assertEqual(row["t_stop"], "")

    def test_cli_reindex_and_incremental_append_use_the_complete_plan(self):
        shutil.copyfile("sims/batch_plan.csv", self.sims / "batch_plan.csv")
        first, _, third = batch.read_plan(["E01"], limit=3)
        index = batch.DATA / "index.csv"

        def publish(run):
            root = zarr.open_group(run.store, mode="w-", zarr_format=2)
            root.attrs.update(run_id=run.run_id, example=run.example, split=run.split, qc={})
            root.create_group("params").attrs.update(wall_time_s=1)
            run.marker.touch()

        def assignments():
            with index.open(encoding="utf-8", newline="") as source:
                return {r["run_id"]: (r["split"], r["plan_split"]) for r in csv.DictReader(source)}

        publish(first)
        self.assertEqual(main(["sim", "batch", "--reindex"]), 0)
        self.assertEqual(assignments(), {"E01_0001": ("test", "train")})
        publish(third)
        batch.append(index, batch.INDEX, batch.index_row(third.store))
        expected = {"E01_0001": ("test", "train"), "E01_0003": ("val", "train")}
        self.assertEqual(assignments(), expected)
        self.assertEqual(main(["sim", "batch", "--reindex"]), 0)
        self.assertEqual(assignments(), expected)

    def test_window_diagnostics_in_progress_and_rebuilt_index(self):
        run = self.run
        metrics = dict(rule_version=batch.qc.RULE_VERSION, t_stop=16.7, qc_window_end=17.2,
                       truncated_at_stop=True,
                       energy_error=.046, energy_error_full=.184, energy_error_window=.046)
        with patch.object(batch, "solve", return_value=dict(metrics, passed=True)), \
                patch.object(batch, "convert_verified", return_value={"zarr_MB": 1}):
            stats = batch.process(run, 1)
        self.assertEqual(json.loads(stats["qc"]), metrics)
        root = zarr.open_group(run.store, mode="w-", zarr_format=2)
        root.attrs.update(run_id=run.run_id, tags="bottoming_out truncated_at_stop",
                          qc=dict(metrics, tags="truncated_at_stop"))
        root.create_group("params").attrs.update(wall_time_s=9)
        run.marker.touch()
        batch.reindex()
        with (batch.DATA / "index.csv").open(newline="") as source:
            row, = csv.DictReader(source)
        self.assertEqual(row["tags"], "bottoming_out truncated_at_stop")
        for key, value in metrics.items():
            self.assertEqual(row[key], str(value))


class TestSelection(unittest.TestCase):
    def test_order_and_limit_are_applied_after_selection(self):
        self.assertEqual(len({run.example for run in batch.read_plan(limit=10)}), 10)
        self.assertIn("E10", [r.example[:3] for r in batch.read_plan(limit=2)])
        self.assertEqual([r.run_id for r in batch.read_plan(["E04", "E09"], limit=2)],
                         ["E04_0001", "E09_0001"])
        self.assertEqual([r.run_id for r in batch.read_plan(["E04", "E09"], "plan", 2)],
                         ["E04_0001", "E04_0002"])

    def test_dry_run_has_no_side_effects(self):
        with patch.object(batch, "reindex") as index, patch.object(scheduler, "execute") as execute, \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(scheduler.main(["--examples", "E04", "E09", "--limit", "2", "--dry-run"]), 0)
            self.assertIn("2 rows", output.getvalue())
            index.assert_not_called()
            execute.assert_not_called()
