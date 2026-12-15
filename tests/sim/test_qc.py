"""Regression cases for Engine cycle diagnostics and native T01 CSV evidence."""

import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from crashbench.sims.history import export_history
from crashbench.sims.qc import RULE_VERSION, evaluate, log_failure, read_history


ENGINE = """\
   CYCLE    TIME       TIME-STEP  ELEMENT          ERROR  I-ENERGY
       0   0.000      0.1000E-02 SHELL          1   0.0%   0.000
     100   0.090      0.5000E-03 INTER          3  -1.5%   70.00
     NORMAL TERMINATION
"""

HISTORY = """\
"time","INTERNAL ENERGY","KINETIC ENERGY","ROTATION ENERGY","EXTERNAL WORK","HOURGLASS ENERGY","TIME STEP","plate     HE ",
0,0,100,0,2,0,0.001,0
0.05,50,35,5,-8,2,0.0008,3
0.10,80,8,1,-8,1,0.0006,4
"""


class QualityGates(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.output = self.run_dir / "case_0001.out"
        self.output.write_text(ENGINE)
        self.history = self.run_dir / "caseT01.csv"
        self.history.write_text(HISTORY)

    def test_combines_native_and_history_samples(self):
        self.assertEqual(read_history(self.history)[-1]["plate HE"], 4)
        result = evaluate(self.run_dir)
        self.assertTrue(result["passed"], result)
        self.assertAlmostEqual(result["hg_ratio"], 2 / 50)
        self.assertAlmostEqual(result["part_he_ratio"], 4 / 80)
        self.assertAlmostEqual(result["energy_error"], 0.015)
        self.assertAlmostEqual(result["dt_drop"], 2)

    def rebound(self, *, speed=1, late_error=18.4, early_error=-4.6, late_step=.001):
        self.output.write_text(
            f"0 0 .001 SHELL 1 0%\n100 .75 .001 SHELL 1 {early_error}%\n"
            f"200 .76 {late_step} SHELL 1 {late_error}%\nNORMAL TERMINATION\n")
        self.history.write_text(
            "time,INTERNAL ENERGY,KINETIC ENERGY,ROTATION ENERGY,EXTERNAL WORK,"
            "HOURGLASS ENERGY,TIME STEP,DATABASE_HISTORY_NODE 5 VZ,\n"
            "0,0,100,0,0,0,.001,-3\n"
            ".2,98,1,0,0,0,.001,-1\n"
            f".3,97,1,0,0,0,.001,{speed}\n"
            ".75,94,2,0,0,0,.001,-1\n"
            f".8,99,1,0,0,0,.001,{speed}\n")

    def test_interpolated_first_stop_and_independent_clocks(self):
        self.rebound()
        result = evaluate(self.run_dir)
        self.assertTrue(result["passed"], result)
        self.assertTrue(result["truncated_at_stop"])
        self.assertAlmostEqual(result["t_stop"], .25)
        self.assertAlmostEqual(result["qc_window_end"], .75)
        self.assertAlmostEqual(result["energy_error_full"], .184)
        self.assertAlmostEqual(result["energy_error_window"], .046)
        self.assertAlmostEqual(result["energy_error"], .046)
        # A transient exactly at the cutoff on either clock must still fail.
        self.rebound(early_error=5)
        self.assertFalse(evaluate(self.run_dir)["passed"])
        self.rebound()
        self.history.write_text(self.history.read_text().replace(".75,94", ".75,93"))
        self.assertFalse(evaluate(self.run_dir)["passed"])

    def test_clean_rebound_and_no_stop(self):
        self.rebound(late_error=4.9)
        result = evaluate(self.run_dir)
        self.assertTrue(result["passed"])
        self.assertFalse(result["truncated_at_stop"])
        self.assertAlmostEqual(result["energy_error"], .049)
        self.rebound(speed=-.001)
        result = evaluate(self.run_dir)
        self.assertFalse(result["passed"])
        self.assertIsNone(result["t_stop"])
        self.assertEqual(result["energy_error_full"], result["energy_error_window"])

    def test_late_history_failure_can_be_truncated_but_other_gates_stay_full(self):
        self.rebound(late_error=1)
        self.history.write_text(self.history.read_text().replace(".8,99", ".8,110"))
        result = evaluate(self.run_dir)
        self.assertTrue(result["truncated_at_stop"])
        self.assertAlmostEqual(result["energy_error_full"], .11)
        self.rebound(late_step=.0001)
        self.history.write_text(self.history.read_text().replace(".8,99,1,0,0,0", ".8,99,1,0,0,11"))
        result = evaluate(self.run_dir)
        self.assertFalse(result["passed"])
        self.assertFalse(result["truncated_at_stop"])
        self.assertIn("dt_drop", result["reason"])
        self.assertIn("hg_ratio", result["reason"])

    def test_log_upgrade_preserves_unversioned_failures(self):
        path = self.run_dir / "failed.csv"
        path.write_text('run_id,reason\nold,"solver, failed"\n')
        self.rebound(speed=-1)
        log_failure(self.run_dir, "new", evaluate(self.run_dir))
        with path.open(newline="") as source:
            old, new = csv.DictReader(source)
        self.assertEqual((old["reason"], old["rule_version"]), ("solver, failed", ""))
        self.assertEqual((new["run_id"], new["rule_version"]), ("new", RULE_VERSION))
        self.assertAlmostEqual(float(new["energy_error_full"]), .184)

    def test_native_e01_mid_history(self):
        # Byte-for-byte copy, including the converter's non-UTF-8 title padding.
        fixture = Path(__file__).parent / "fixtures" / "E01_midT01.csv.gz"
        raw = gzip.decompress(fixture.read_bytes())
        self.assertIn(b"\x8fqV", raw)
        self.history.write_bytes(raw)
        rows = read_history(self.history)
        self.assertEqual(len(rows), 481)
        self.assertEqual(rows[0]["DATABASE_HISTORY_NODE 2449 VZ"], -11.5)
        self.assertAlmostEqual(rows[-1]["TH-INTER 1 CONTACT FNZ"], 196.3071)
        result = evaluate(self.run_dir)
        self.assertTrue(result["passed"], result)
        self.assertAlmostEqual(result["part_he_ratio"], 0.9602423 / 6497.548)
        stats = export_history(self.run_dir / "case.k", {
            "params": {"mass": 100, "velocity": 11.5, "end_time": 24.05},
            "history_ms": 0.05,
        })
        self.assertEqual(stats["velocity_source"], "DATABASE_HISTORY_NODE 2449 VZ")
        self.assertAlmostEqual(stats["final_vz_m_s"], 0.6060218)
        self.assertAlmostEqual(stats["peak_force_kN"], 115.347914, places=5)

    def test_bom_and_ambiguous_native_labels(self):
        self.history.write_bytes(HISTORY.encode("utf-8-sig"))
        self.assertIn("time", read_history(self.history)[0])
        self.history.write_bytes(
            b'"time","DATABASE_HISTORY_NODE 7 VZ   abc","DATABASE_HISTORY_NODE 7 VZ   \x8f",\r\n')
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            read_history(self.history)

    def test_contact_ids_and_embedded_padding_bytes(self):
        self.history.write_bytes(
            b'"time","TH-INTER   1 CONTACT   FNZ   \x8f\r ",'
            b'"TH-INTER  2 CONTACT_OPTION_SURFACE_TO_SURFACE   FNZ    /r\x7f ",\r\n'
            b'0,1,2\r\n')
        self.assertEqual(read_history(self.history), [{
            "time": 0, "TH-INTER 1 CONTACT FNZ": 1,
            "TH-INTER 2 CONTACT_OPTION_SURFACE_TO_SURFACE FNZ": 2,
        }])

    def test_transient_history_failures_are_not_masked_by_recovery(self):
        self.history.write_text(HISTORY.replace("35,5,-8,2,0.0008", "26,5,-8,5,0.0001"))
        result = evaluate(self.run_dir)
        self.assertFalse(result["passed"])
        for key in ("hg_ratio", "energy_error", "dt_drop"):
            self.assertIn(key, result["reason"])
        self.assertAlmostEqual(result["energy_error"], 0.1)

    def test_rejects_energy_limit_and_abnormal_termination(self):
        self.output.write_text(ENGINE.replace("-1.5%", "-5.0%").replace(
            "NORMAL TERMINATION", "NEGATIVE VOLUME IN ELEMENT 1\nABNORMAL TERMINATION"
        ))
        result = evaluate(self.run_dir)
        self.assertEqual(result["termination"], "abnormal")
        self.assertTrue(result["negative_volume"])
        self.assertIn("energy_error", result["reason"])
        self.assertFalse(result["passed"])

    def test_incomplete_evidence_and_failure_log(self):
        log_failure(self.run_dir, "pass", evaluate(self.run_dir))
        for attempt, data in enumerate(("", HISTORY.replace("0.0006", "nan"))):
            self.history.write_text(data)
            result = evaluate(self.run_dir)
            self.assertFalse(result["passed"])
            log_failure(self.run_dir, f"case-{attempt}", result)
        with (self.run_dir / "failed.csv").open(newline="") as source:
            failures = list(csv.DictReader(source))
        self.assertEqual([row["run_id"] for row in failures], ["case-0", "case-1"])
        self.assertTrue(all("time history" in row["reason"] for row in failures))
        self.output.rename(self.run_dir / "case_0000.out")
        self.assertFalse(evaluate(self.run_dir)["passed"])
