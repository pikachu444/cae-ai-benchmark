from power30 import classify, intervals, validate
import unittest


class TestPower(unittest.TestCase):
    def setUp(self):
        self.frames = [
            {"t": i, "power.draw": "89.2", "clocks.sm": 1350} for i in range(5, 100, 10)
        ]

    def test_enter_exit(self):
        period = intervals(
            [
                dict(Id=507, RecordId=2, at="1970-01-01T00:00:59Z"),
                dict(Id=506, RecordId=1, at="1970-01-01T00:00:15Z"),
            ]
        )
        v = classify(0, 100, period, self.frames)
        self.assertFalse(v["time_comparable"])
        self.assertEqual(v["overlap_s"], 44)
        self.assertEqual(v["period"], "mixed")

    def test_incomplete(self):
        self.assertFalse(classify(0, 100, [], [])["time_comparable"])
        self.assertFalse(classify(0, 100, [], self.frames, False)["time_comparable"])
        self.assertFalse(
            classify(0, 100, [], self.frames, True, False)["time_comparable"]
        )
        self.assertTrue(classify(0, 100, [], self.frames)["time_comparable"])

    def test_open(self):
        v = classify(0, 100, [(-1, float("inf"))], self.frames)
        self.assertEqual(v["period"], "standby")
        self.assertFalse(v["time_comparable"])
        self.assertEqual(v["overlap_s"], 100)

    def test_timing_does_not_enter_score(self):
        r = dict(
            stopped="fixed_N",
            updates=800,
            samples=800,
            relative_pct=5,
            rmse_mm=0.1,
            trace=[
                dict(step=t, objective=1, relative_pct=5, rmse_mm=0.1)
                for t in range(200, 801, 200)
            ],
        )
        s = dict(case_pct=5, case_mm=0.1)
        self.assertTrue(validate(r, s, 800))
        self.assertTrue(validate(dict(r, seconds=10000), s, 800))
        for change in (
            dict(samples=700),
            dict(stopped="time"),
            dict(relative_pct=7),
            dict(trace=[]),
        ):
            with self.assertRaises(AssertionError):
                validate(dict(r, **change), s, 800)
