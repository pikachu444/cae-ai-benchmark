"""No GPU or network request. Verify real inventory, prior ownership and launch boundaries."""

import unittest
from unittest.mock import patch
import dispatch19
import plan16
from schedule19 import CHECK, OUT, PREVIOUS, inventory, schedule, evidence, code
from context import rd


class TestOrder(unittest.TestCase):
    def test_full_without_performance_gate(self):
        full, kept = inventory()
        self.assertEqual(len(kept), 8)
        self.assertEqual(len(full), 102)
        for name, count in (
            ("figconvunet", 15),
            ("meshgraphnet_ar", 12),
            ("geotransolver", 15),
        ):
            self.assertEqual(sum(s["model"] == name for s in full), count)

    def test_one_example_and_no_repeat(self):
        full, kept = inventory()
        assigned = set(kept)
        for k, (_, jobs) in schedule().items():
            if k != CHECK:
                self.assertEqual(len({s["ex"] for s in jobs}), 1)
                for s in jobs:
                    self.assertNotIn("control", s)
                    self.assertNotIn(s["id"], assigned)
                    assigned.add(s["id"])
        self.assertEqual(assigned, {s["id"] for s in full})

    def test_only_six_diagnostics(self):
        q = schedule()[CHECK][1]
        self.assertEqual(len(q), 6)
        for m, lr in (("meshgraphnet_ar", 0.000025), ("figconvunet", 0.0064)):
            self.assertEqual(
                {
                    s["ex"]
                    for s in q
                    if s["model"] == m and s["updates"] == 800 and s["rate"] == lr
                },
                {"E03", "E07", "E10"},
            )

    def test_handoff_refuses_old_or_untested_release(self):
        with (
            patch.object(dispatch19, "check", side_effect=RuntimeError("hold")),
            patch.object(plan16, "tasks", plan16.tasks),
            patch.object(plan16, "layout", plan16.layout),
            patch.object(plan16, "code_for", plan16.code_for),
        ):
            dispatch19.install()
            with self.assertRaisesRegex(RuntimeError, "hold"):
                plan16.tasks(CHECK)

    def test_original_guards(self):
        src = dispatch19.source("FAKE")
        self.assertIn('PLAN["zip_sha256"]', src)
        self.assertIn('PLAN["controller19"]["adapt19.py"]', src)
        self.assertIn("remote_control(", src)
        self.assertIn("guard.publish()", src)
        self.assertIn("for i in range(2)", src)
        self.assertEqual(len(PREVIOUS), 2)

    def test_gradients_and_journal(self):
        self.assertEqual(set(evidence()), {"ar", "geo"})
        self.assertEqual(code()["adapt19.py"], rd(OUT / "ar/verified.json")["adapter"])
        self.assertEqual(rd(OUT / "hold.json")["wave"], PREVIOUS[-1])

    def test_estimates_and_capacity(self):
        grid = schedule()
        with patch.object(plan16, "tasks", side_effect=grid.__getitem__):
            for name in grid:
                q = plan16.layout(name)
                self.assertEqual(len(q["slots"]), 2)
                self.assertTrue(all(q["slots"]))
                self.assertGreater(plan16.bound(name), max(q["expected_s"]) + 330)
                self.assertLessEqual(plan16.bound(name), 42000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
