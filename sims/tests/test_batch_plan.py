"""Check the committed plan and physical clearances without invoking a solver."""

from collections import Counter, defaultdict
import csv
from itertools import product
import json
from math import dist
from pathlib import Path
import tempfile
import unittest

from sims import make_batch_plan as plan
from sims.generators.common import parameters
from sims.tests.test_generators import fields, read_cards


class BatchPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with plan.PLAN.open(encoding="utf-8", newline="") as source:
            cls.rows = list(csv.DictReader(source))
        cls.params = defaultdict(lambda: defaultdict(list))
        for row in cls.rows:
            cls.params[row["example"][:3]][row["split"]].append(json.loads(row["params"]))

    def test_reproducible_and_unique(self):
        self.assertEqual(self.rows, list(plan.rows()))
        self.assertEqual(len(self.rows), 1355)
        self.assertEqual(len({r["run_id"] for r in self.rows}), len(self.rows))
        self.assertEqual(len({(r["example"], r["params"]) for r in self.rows}), len(self.rows))
        for r in self.rows:
            code = r["example"][:3]
            self.assertRegex(r["run_id"], rf"^{code}_[0-9]{{4}}$")
            self.assertEqual(r["example"], plan.EXAMPLES[code].__name__.split(".")[-1])
            if r["split"] == "contact_study":
                self.assertIn("contact_study", r["tags"])

    def test_main_stratification(self):
        for code, count in plan.MAIN.items():
            group = self.params[code]
            train, val, test = (group[s] for s in ("train", "val", "test"))
            self.assertEqual(len(train), round(0.8 * count))
            self.assertEqual(len(val), round(0.1 * count))
            self.assertEqual(len(test), count - len(train) - len(val))
            for key, (low, high) in plan.EXAMPLES[code].PARAM_RANGES.items():
                if code == "E07" and key == "offset":
                    for split in (train, val, test, group["ood"]):
                        self.assertEqual(Counter(p[key] for p in split),
                                         {0.0: len(split)//2, 0.4: len(split)//2})
                    continue
                bins = [int((p[key] - low) * count / (high - low)) for p in train + val + test]
                self.assertEqual(sorted(bins), list(range(count)), (code, key))

    def test_extrapolation_is_explicit_and_bounded(self):
        for code, module in plan.EXAMPLES.items():
            ranges = module.PARAM_RANGES
            self.assertEqual(len(self.params[code]["ood"]), 8)
            for split, samples in self.params[code].items():
                for p in samples:
                    result = parameters(p, ranges, code)
                    self.assertNotIn("ood", result)
                    outside = [(key, lo, hi) for key, (lo, hi) in ranges.items()
                               if not lo <= p[key] <= hi]
                    self.assertEqual(len(outside), int(split == "ood"))
                    if outside:
                        key, lo, hi = outside[0]
                        self.assertAlmostEqual(max(lo - p[key], p[key] - hi), 0.1 * (hi - lo))
                        with self.assertRaises(ValueError):
                            parameters({**p, "ood": False}, ranges, code)
                        with self.assertRaises(ValueError):
                            parameters({**p, key: hi + 0.11 * (hi - lo)}, ranges, code)

    def test_contact_matrix_and_welded_sheet_clearances(self):
        for code, (key, gaps) in plan.GAPS.items():
            samples = self.params[code]["contact_study"]
            self.assertEqual(len(samples), 10)
            self.assertEqual({(p["friction"], p[key]) for p in samples[:9]},
                             set(product((0.1, 0.2, 0.3), gaps)))
            if key != "assembly_gap":
                continue  # Panel and module gaps are checked in test_multipart.
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
                for p in samples[:3]:
                    deck = plan.EXAMPLES[code].generate(p, folder)
                    meta = json.loads(deck.with_suffix(".json").read_text(encoding="utf-8"))
                    xyz = [fields(row[8:], 16) for row in read_cards(deck)["*NODE"][0]]
                    gauges = {part["id"]: part["thickness"] for part in meta["parts"]}
                    self.assertTrue(meta["connectors"])
                    for weld in meta["connectors"]:
                        a, b = weld["nodes"]
                        shells = sum(gauges[k] for k in weld["parts"]) / 2
                        self.assertAlmostEqual(dist(xyz[a - 1], xyz[b - 1]) - shells, p[key])
