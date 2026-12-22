from unittest import TestCase
from decision27 import names, decide


def sample(a, b, seed=41):
    return [
        dict(
            arm=arm,
            ex=ex,
            case_pct=(a if ex == "E03" else b)
            if arm == "radii"
            else (0.1 if arm == "global_z" else 100),
            seed=seed,
            updates=800,
            rate=5e-5,
            machine="RTX3060",
            initial="i",
            order="j",
            cases=ex,
        )
        for k, ex, arm in names(seed)
    ]


class Plan(TestCase):
    def test_equal_boundary(self):
        self.assertEqual(decide(sample(95, 93))["decision"], "adopt")

    def test_repeat(self):
        self.assertEqual(decide(sample(90, 96))["decision"], "repeat")

    def test_two_losses(self):
        self.assertEqual(decide(sample(105, 109))["decision"], "retain")

    def test_ambiguous(self):
        self.assertEqual(
            decide(sample(88, 101) + sample(89, 86, 42))["decision"], "retain"
        )

    def test_confirmed(self):
        self.assertEqual(
            decide(sample(91, 97) + sample(90, 90, 42))["decision"], "adopt"
        )

    def test_matching(self):
        for k, v in (
            ("machine", "Oracle"),
            ("order", "other"),
            ("initial", "test"),
            ("rate", 0),
            ("cases", "other"),
        ):
            a = sample(90, 90)
            a[0][k] = v
            self.assertRaises(AssertionError, decide, a)
