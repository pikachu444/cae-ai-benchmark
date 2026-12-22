from schedule31 import speed_windows, benefit, summarize
import unittest


class Dispatch(unittest.TestCase):
    def test_crossing(self):
        points = [dict(t=i * 10, step=i * 20, elapsed=i) for i in range(10)]
        r = speed_windows(points, 15, 65)
        self.assertEqual(r["inside"]["steps"], 80)
        self.assertEqual(r["outside"]["steps"], 60)

    def test_no_normal_window(self):
        self.assertEqual(benefit(None, None, 0), 0)
        self.assertIsNone(benefit((1, 2), None, 20000))

    def test_exchange(self):
        self.assertAlmostEqual(benefit((1, 1.5), (0.5, 0.6), 10000), 3200)
        self.assertIsNone(benefit((1, 1.5), (0.5, 0.6), 200))

    def test_mixed_size_and_settings(self):
        a = dict(
            model="m", example="E03", arm="control", n=800, band="earlier", s_step=0.1
        )
        b = dict(a, band="51W", s_step=0.2)
        self.assertEqual(
            summarize(
                [a, dict(b, example="E10"), dict(b, n=200), dict(b, arm="global_z")]
            ),
            [],
        )
        self.assertEqual(summarize([a, b])[0]["delta_s_8000"], 800)
