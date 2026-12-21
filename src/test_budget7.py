"""Check the accounting with fabricated scalar prices only. No model or GPU execution."""

import unittest
from budget7 import POLICY, rd, assigned_cost, slots, describe, sensitivity


class Plan(unittest.TestCase):
    def setUp(self):
        self.policy = rd(POLICY)
        self.tasks = slots(self.policy)

    def test_counts(self):
        info = describe(self.policy)
        self.assertEqual(
            (info["base"], info["pilot_scenario"], info["extra_only_if_spare"]), (108, 72, 90)
        )
        self.assertEqual((info["unbound_main"], info["equivalents_scenario"]), (6, 115.2))
        self.assertIsNone(info["final_N"])
        for row in self.tasks:
            if row["example"] in ("E8", "E9", "09"):
                self.assertNotEqual(row["model"], "meshgraphnet_ar")

    def test_no_implicit_cost(self):
        with self.assertRaises(ValueError):
            assigned_cost(self.policy, self.tasks, 7)

    def dummy(self):
        for row in self.tasks:
            row.update(
                device="T4",
                model=row["model"] or "dummy",
                evidence="corrected_measured",
                evidence_sha256="dummy",
                commit="dummy",
                batch=1,
                effective_s_step=0.5,
                setup_seconds=0,
            )

    def test_bound(self):
        self.dummy()
        result = assigned_cost(self.policy, self.tasks, 0)
        self.assertEqual(result["ceiling_N"], 3500)
        self.assertAlmostEqual(result["total_h"], 56)
        self.assertAlmostEqual(sensitivity(self.policy, self.tasks)[1]["gpu_h_if_0.5s"], 48)
        self.tasks[0].update(device="RTX3060")
        self.assertEqual(assigned_cost(self.policy, self.tasks, 0)["ceiling_N"], 0)
        self.assertGreater(assigned_cost(self.policy, self.tasks, 7)["ceiling_N"], 3500)

    def test_incomplete_grid_or_batch(self):
        self.dummy()
        with self.assertRaises(ValueError):
            assigned_cost(self.policy, self.tasks[:-1], 0)
        self.tasks[0]["batch"] = 2
        with self.assertRaises(ValueError):
            assigned_cost(self.policy, self.tasks, 0)


if __name__ == "__main__":
    unittest.main()
