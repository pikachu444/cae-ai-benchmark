"""Dry handoff and queue checks. No live marker, worker, quota or remote API."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import admission
import continue16 as cont
import plan16
from gate16 import NEMO, RATES, SEARCH, pilot_jobs

from context import dump, rd, sha


class Admission(unittest.TestCase):
    def test_batches(self):
        for names, count in [([], 30), ([NEMO[0]], 45), ([NEMO[1]], 42), (NEMO, 102)]:
            outcomes = {m: dict(passed=m in names, rate=RATES[m]) for m in NEMO}
            batches = admission.batches(outcomes)
            ids = [v["id"] for q in batches for v in q["jobs"]]
            self.assertEqual(len(ids), count)
            self.assertEqual(len(set(ids)), count)
            self.assertEqual(
                batches[0]["wave"],
                "cae-v16-" + ("nemo" if names else "crash") + "-impact",
            )

    def test_extension_layout(self):
        original = plan16.layout
        with tempfile.TemporaryDirectory() as name, ExitStack() as scope:
            root = Path(name)
            jobs = [
                dict(j, id=j["id"][:-1] + "edge", rate=RATES[j["model"]] * 4)
                for j in pilot_jobs([NEMO[0]])
            ]
            dump(root / "first.json", dict(extension=jobs))
            scope.enter_context(patch.object(admission, "B", root))
            scope.enter_context(
                patch.object(admission, "tasks", return_value=("pilots", jobs))
            )
            scope.enter_context(patch.object(plan16, "tasks", plan16.tasks))
            scope.enter_context(patch.object(plan16, "layout", original))
            admission.install()
            spec = plan16.layout("cae-v16-edge")
            self.assertEqual(spec["eligibility"], sha(root / "first.json"))
            self.assertEqual(spec["n"], 800)
            self.assertEqual(sorted(map(len, spec["slots"])), [1, 2])
            self.assertGreaterEqual(plan16.bound("cae-v16-edge"), 3600)
        self.assertIs(plan16.layout, original)

    def handoff(self, operator):
        with tempfile.TemporaryDirectory() as name, ExitStack() as scope:
            root = Path(name)
            r, d, b = root / "review10", root / "review16", root / "decision"
            b.mkdir()
            mark = root / "test-status.md"
            mark.write_text("old")
            f = r / SEARCH
            f.mkdir(parents=True)
            dump(d / "queue.json", dict(wave=SEARCH, stage="dispatch"))
            for attr, value in [("D", d), ("R", r), ("B", b), ("MARK", mark)]:
                scope.enter_context(patch.object(cont, attr, value))
            scope.enter_context(patch.object(cont, "active", return_value=None))

            def advance(_):
                self.assertFalse((r / "STOP").exists() or (f / "STOP").exists())
                if not (f / "terminal.json").exists():
                    self.assertFalse((d / "STOP").exists())
                    dump(f / "terminal.json", dict(state="complete"))
                elif not (d / "issue.json").exists():
                    self.assertTrue((d / "STOP").exists())
                    if operator:
                        (d / "STOP").write_text("operator")
                    dump(f / "verified.json", dict(count=30))
                    dump(f / "closed.json", dict(restored=True))
                    dump(
                        d / "released.json",
                        dict(basis={SEARCH: sha(f / "verified.json")}),
                    )
                    dump(d / "issue.json", dict(kind="InterruptedError"))

            scope.enter_context(patch.object(cont.time, "sleep", side_effect=advance))
            if operator:
                with self.assertRaises(AssertionError):
                    cont.wait_for_receipt()
                self.assertEqual((d / "STOP").read_text(), "operator")
            else:
                cont.wait_for_receipt()
                self.assertEqual(
                    rd(b / "handoff.json")["receipt"], sha(f / "verified.json")
                )
                self.assertTrue((b / "superseded/released.json").exists())
                self.assertFalse((d / "STOP").exists())

    def test_after_verified_receipt_only(self):
        self.handoff(False)

    def test_operator_stop_is_preserved(self):
        self.handoff(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
