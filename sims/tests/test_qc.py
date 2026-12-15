"""Regression cases for Engine cycle diagnostics and native T01 CSV evidence."""

import csv
import tempfile
import unittest
from pathlib import Path

from sims.qc import evaluate, log_failure, read_history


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
