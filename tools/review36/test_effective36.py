import unittest
from copy import deepcopy

from effective36 import estimate, GEO


class Estimate(unittest.TestCase):
    def setUp(self):
        self.specs = {k: dict(model=GEO, ex=k, track="p1_dynamic", updates=8000)
                      for k in ["E07", "E08", "E09"]}
        self.book = {"jobs": {k: dict(owner="pc", spec=v, run_id=k, stage="training")
                              for k, v in self.specs.items()}}
        self.book["jobs"]["E09"]["stage"] = "profiled"

    def eta(self, read):
        return estimate(self.book, self.specs, "2026-12-23T03:00:00+00:00",
                        {GEO: 0.45}, {k: {"nodes": {"mean": 10}} for k in self.specs},
                        1.5, read)

    def test_two_views_one_active(self):
        before = deepcopy(self.book)
        def read(k, r):
            return (dict(run_id=k, step=8000 if k == "E07" else 4000), k=="E07")
        result = self.eta(read)
        self.assertEqual(before, self.book)
        self.assertEqual(result["conditional"]["regular_hours"], 1.5)
        self.assertEqual(result["conditional"]["limited_hours"], 2.25)
        self.assertEqual(result["counts"]["awaiting_ledger"], 1)
        self.assertEqual(result["counts"]["verified"], 0)
        self.assertEqual(result["current"], "E08")
        self.assertEqual(result["geo_remaining"], 2)

    def test_no_double_active(self):
        with self.assertRaises(AssertionError):
            self.eta(lambda k, r: (dict(run_id=k, step=123), False))

    def test_receipt_cannot_close_partial(self):
        with self.assertRaises(AssertionError):
            self.eta(lambda k, r: (dict(run_id=k, step=7999), True))

    def test_hold_separate(self):
        self.book["model_hold"] = {GEO: {}}
        result = self.eta(lambda k, r: (dict(run_id=k, step=8000), True))
        self.assertEqual(result["runnable"]["limited_hours"], 0)
        self.assertEqual(result["conditional"]["limited_hours"], 1.5)
