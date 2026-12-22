from probe29 import PROBE, FIELDS, separate
import unittest


class Probe(unittest.TestCase):
    def setUp(self):
        self.job = dict(
            stage="after_geo27", owner="pc", cost=42, **{x: x for x in FIELDS}
        )
        self.proof = dict(
            key=PROBE, steps=200, stage="measured", **{x: x for x in FIELDS}
        )

    def test_scope(self):
        revised = separate(self.job, self.proof, True)
        self.assertNotIn("session", revised)
        self.assertEqual(revised["closed_probe"]["session"], self.job["session"])
        self.assertEqual(revised["cost"], 42)
        self.assertEqual(revised["stage"], "after_geo27")

    def test_reject_live(self):
        with self.assertRaises(AssertionError):
            separate(self.job, self.proof, False)
        for bad in [dict(steps=10), dict(stage="training"), dict(run_id="new")]:
            with self.assertRaises(AssertionError):
                separate(self.job, dict(self.proof, **bad), True)
