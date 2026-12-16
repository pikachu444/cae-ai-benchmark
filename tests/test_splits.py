"""Lock the public assignments to the running batch's fixed plan."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import unittest

from crashbench.data.splits import assign_splits


class SplitTests(unittest.TestCase):
    def test_checked_in_plan_matches_legacy_batch(self):
        with Path("sims/batch_plan.csv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        splits = assign_splits(rows)
        self.assertEqual(splits, assign_splits(reversed(rows)))

        counts = defaultdict(Counter)
        for row in rows:
            split = splits[row["run_id"]]
            counts[row["example"][:3]][split] += 1
            if row["split"] in ("ood", "contact_study"):
                self.assertEqual(split, row["split"])
        labels = ("train", "val", "test", "ood", "contact_study")
        self.assertEqual({code: tuple(group[k] for k in labels) for code, group in counts.items()}, {
            "E01": (96, 12, 12, 8, 0),
            "E02": (59, 8, 8, 8, 0),
            "E03": (120, 15, 15, 8, 0),
            "E04": (120, 15, 15, 8, 0),
            "E05": (104, 13, 13, 8, 0),
            "E06": (96, 12, 12, 8, 10),
            "E07": (96, 12, 12, 8, 10),
            "E08": (112, 14, 14, 8, 10),
            "E09": (120, 15, 15, 8, 10),
            "E10": (56, 7, 7, 8, 10),
        })
        expected = {
            "E01_0001": "test", "E01_0003": "val", "E01_0083": "train",
            "E02_0057": "test", "E02_0013": "val", "E02_0014": "train",
            "E07_0121": "contact_study", "E10_0081": "ood", "E10_0022": "val",
        }
        self.assertEqual({key: splits[key] for key in expected}, expected)

    def test_custom_seed_and_fractions(self):
        rows = [dict(example="E01", run_id=str(i), split="train") for i in range(10)]
        splits = assign_splits(rows, seed=1, fractions=(0.5, 0.3, 0.2))
        self.assertEqual(Counter(splits.values()), {"train": 5, "val": 3, "test": 2})
        self.assertNotEqual(splits, assign_splits(rows, seed=2, fractions=(0.5, 0.3, 0.2)))
