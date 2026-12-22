import unittest
from progress29 import lines


class ValidationTable(unittest.TestCase):
    def setUp(self):
        self.a = dict(
            model="m",
            ex="E03",
            seed=41,
            arm="control",
            rate=0.1,
            initial="a",
            order="o",
            cases="k",
            case_pct=20,
            zero=100,
            train_mean=50,
            matched_mean=10,
        )
        self.b = dict(self.a, arm="global_z", case_pct=19)

    def test_gain_and_references(self):
        record = lines([self.a, self.b])[-1]
        self.assertIn("+5.00", record)
        self.assertIn("100.000 | 50.000 | 10.000", record)

    def test_reject_unmatched_or_duplicate(self):
        for b in [
            self.a,
            dict(self.b, order="diff"),
            dict(self.b, matched_mean=11),
            dict(self.b, initial="new"),
        ]:
            with self.assertRaises(AssertionError):
                lines([self.a, b])

    def test_unfinished(self):
        self.assertIn("20.000 | — | — | —", lines([self.a])[-1])
