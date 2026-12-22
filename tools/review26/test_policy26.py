from copy import deepcopy
from unittest import TestCase

from build26 import worker
from lane25 import baseline
from policy26 import (
    held_models,
    next_failure,
    outcome,
    pending,
    plan,
    reconnect,
    safe_pair,
    slots,
    validate,
)
from rules25 import inventory
from worker25 import windows_source


class Policy(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.approved = {s["id"]: s for s in inventory()[0]}

    def setUp(self):
        # Each scenario starts from the frozen roster, independent of current K2 transfers.
        self.q = dict(
            jobs={
                k: dict(owner="pc", stage="reserved", spec=deepcopy(s))
                for k, s in self.approved.items()
            }
        )
        self.jobs = validate(self.q, self.approved)
        for row in self.jobs.values():
            if row["spec"]["ex"] == "E08":
                row.update(stage="verified", score={"case_pct": 10})
            elif row["owner"] == "pc":
                row.update(stage="reserved")
                row.pop("score", None)
        self.profile = dict(
            step=200, peak=1_450_000_000, reserved=500_000_000, paused=0
        )

    def test_schedule(self):
        keys = pending(self.jobs, set())
        labels = [self.jobs[k]["spec"]["ex"] for k in keys]
        self.assertEqual(labels[0], "E07")
        self.assertLess(labels.index("E10"), labels.index("E09"))
        self.assertLess(labels.index("E09"), labels.index("E8"))
        self.assertFalse(any(self.jobs[k]["owner"] != "pc" for k in keys))

    def test_gate(self):
        r = next(v for v in self.jobs.values() if v["spec"]["ex"] == "E08")
        r["score"]["case_pct"] = baseline()["matched_mean"]
        held = held_models(self.jobs, baseline()["matched_mean"])
        self.assertEqual(held, {r["spec"]["model"]})
        self.assertFalse(
            any(self.jobs[k]["spec"]["model"] in held for k in pending(self.jobs, held))
        )

    def test_quarantine(self):
        first = pending(self.jobs, set())[0]
        self.jobs[first]["stage"] = "quarantined"
        self.assertNotIn(first, pending(self.jobs, set()))

    def test_bad_rate(self):
        next(iter(self.jobs.values()))["spec"]["rate"] = 123
        self.assertRaises(AssertionError, validate, self.q, self.approved)

    def test_mixed_owners(self):
        self.jobs[pending(self.jobs, set())[0]]["owner"] = "k2"
        self.assertRaises(AssertionError, validate, self.q, self.approved)

    def test_probe_then_resume(self):
        mode, keys = plan(self.jobs, set(), 1)
        self.assertEqual(mode, "measure")
        self.jobs[keys[0]].update(stage="profiled", profile=self.profile)
        self.assertEqual(plan(self.jobs, set(), 1), ("continue", keys))
        mode, second = plan(self.jobs, set(), 2)
        self.assertEqual(mode, "measure")
        self.jobs[second[0]].update(stage="profiled", profile=self.profile)
        self.assertEqual(plan(self.jobs, set(), 2), ("continue", keys + second))

    def test_mixed_resource_limits(self):
        p = self.profile
        self.assertTrue(safe_pair(p, p))
        for alt in [
            dict(step=1),
            dict(paused=1),
            dict(reserved=3_000_000_000),
            dict(peak=4_000_000_000),
        ]:
            self.assertFalse(safe_pair(p, dict(p, **alt)))
        self.assertFalse(safe_pair(p, p, 5_000_000_000))

    def test_slots(self):
        p = dict(
            valid=True,
            slots=2,
            dual_hz=12,
            solo_hz=10,
            ram_pauses=0,
            free_min=800000001,
            fault_alert=False,
        )

        def result(**fields):
            return slots(dict(decision=dict(p, **fields), jobs={}, high=False))

        self.assertEqual(result(), 2)
        for f in [
            dict(fault_alert=True),
            dict(dual_hz=11.99),
            dict(free_min=800000000),
            dict(ram_pauses=1),
            dict(valid=False),
        ]:
            self.assertEqual(result(**f), 1)

    def test_measured_pressure(self):
        self.assertEqual(outcome(2, 10, [1.3] * 2, [1] * 2), "fit")
        self.assertEqual(outcome(2.01, 10, [], []), "memory_wait")
        self.assertEqual(outcome(0, 10, [1.31] * 2, [1] * 2), "paging")
        self.assertEqual(outcome(0, 10, [4], [1] * 2), "fit")

    def test_failures(self):
        s = next_failure({}, "a")
        self.assertFalse(s["block"])
        self.assertTrue(next_failure(s, "a")["block"])
        self.assertFalse(next_failure(s, "b")["block"])
        self.assertFalse(next_failure(next_failure(s, None), "a")["block"])

    def test_disconnect(self):
        snap = dict(wave="a", known=True, active=True, terminal=None, resumable=True)
        self.assertEqual(reconnect(None, "a", 5), "hold")
        self.assertEqual(reconnect(snap, "b", 2), "hold")
        self.assertEqual(reconnect(snap, "a", 20), "follow")
        snap["active"] = False
        self.assertEqual(reconnect(snap, "a", 1), "confirm")
        self.assertEqual(reconnect(snap, "a", 2), "resume")
        snap["resumable"] = False
        self.assertEqual(reconnect(snap, "a", 2), "hold")
        snap["terminal"] = True
        self.assertEqual(reconnect(snap, "a", 2), "collect")

    def test_worker_protocol(self):
        s = worker()
        compile(s, "node26", "exec")
        self.assertIn('save("profile")', s)
        self.assertIn('save("initial")', s)
        self.assertIn('cp = work / ("state-b.pt"', s)
        self.assertIn('sha(cp) == saved["digest"]', s)
        self.assertIn("restore(torch, trial, cp, key)", s)
        old = windows_source()
        for left, right in [
            ("value = trial.update", 'record("training")'),
            ("val = runner16.evaluate", 'record("validated")'),
            ("assert step == trial.samples == 8000", "return 0"),
        ]:
            self.assertEqual(
                s.split(left)[1].split(right)[0], old.split(left)[1].split(right)[0]
            )
