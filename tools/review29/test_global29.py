import unittest
from global29 import PAIRS, ARMS, verdict, rows, P, rd, sha
from decision27 import names


class Verdict(unittest.TestCase):
    def setUp(self):
        self.items = [
            dict(
                ex=e,
                seed=s,
                arm=arm,
                case_pct=20 if arm == "control" else 19,
                model="geotransolver",
                updates=800,
                batch=1,
                rate=5e-5,
                machine="RTX3060",
                role="pilot",
                initial="a",
                order="b",
                cases="c",
                zero=100,
                train_mean=68,
                matched_mean=30,
            )
            for e, s in PAIRS
            for arm in ARMS
        ]

    def decide(self):
        return verdict(self.items, "geotransolver", 5e-5)["decision"]

    def test_all_four(self):
        self.assertEqual(self.decide(), "adopt")

    def test_one_miss(self):
        self.items[7]["case_pct"] = "19.0000000000000001"
        self.assertEqual(self.decide(), "retain")

    def test_partial(self):
        self.items.pop()
        with self.assertRaises(AssertionError):
            self.decide()

    def test_no_radii_mixture(self):
        self.items.extend(
            [dict(r, arm="radii", case_pct=0.01) for r in self.items[::2]]
        )
        self.items[1]["case_pct"] = 21
        self.assertEqual(self.decide(), "retain")

    def test_mismatch(self):
        self.items[1]["initial"] = "x"
        with self.assertRaises(AssertionError):
            self.decide()

    def test_invalid(self):
        self.items[5]["case_pct"] = "NaN"
        with self.assertRaises(AssertionError):
            self.decide()

    def test_seeds(self):
        self.assertEqual(
            {(ex, arm) for _, ex, arm in names(42)},
            {
                (ex, arm)
                for ex in ["E03", "E10"]
                for arm in ("control", "global_z", "radii")
            },
        )

    def test_signed_exploration(self):
        records = [
            r
            for r in rows(P / "validation.csv")
            if r["seed"] == "41" and r["ex"] == "E03"
        ]
        self.assertEqual(len(records), 3)
        for r in records:
            work = P / "gpu" / r["id"]
            receipt = rd(work / "receipt.json")
            self.assertTrue(all(str(receipt[k]) == v for k, v in r.items()))
            self.assertEqual(r["proof"], sha(work / "verified.json"))
            self.assertEqual(r["config"], sha(work / "run.json"))
