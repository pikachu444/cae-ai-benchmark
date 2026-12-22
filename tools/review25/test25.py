import unittest
from memory25 import Watermark, assessment
from worker25 import windows_source, score_source


class Live(unittest.TestCase):
    def test_short_dip(self):
        w = Watermark()
        self.assertFalse(w.low(1, 400000000))
        self.assertFalse(w.low(10.99, 499999999))
        self.assertTrue(w.low(11, 499999999))

    def test_reset(self):
        w = Watermark()
        self.assertFalse(w.low(1, 300000000))
        self.assertFalse(w.low(9, 500000000))
        self.assertFalse(w.low(12, 490000000))

    def test_emergency(self):
        self.assertTrue(Watermark().low(0, 299999999))

    def test_resume(self):
        self.assertFalse(Watermark.recovered(749999999))
        self.assertTrue(Watermark.recovered(750000000))

    def test_pause_ratio(self):
        self.assertEqual(assessment(20, 100, None, False), "fit")
        self.assertEqual(assessment(21, 100, None, False), "pause")

    def test_paging(self):
        self.assertEqual(assessment(0, 10, 1.3, True), "fit")
        self.assertEqual(assessment(0, 10, 1.31, False), "fit")
        self.assertEqual(assessment(0, 10, 1.31, True), "paging")

    def test_no_predicted_floor(self):
        code = windows_source()
        self.assertNotIn("admits(", code)
        self.assertIn("if attempt and not Watermark.recovered(free):", code)
        self.assertNotIn(">= 500_000_000", score_source())

    def test_claim(self):
        self.assertIn('package["pc_owner"]==ident', windows_source())
        self.assertIn('p["pc_owner"]==work.name', score_source())

    def test_checkpoint(self):
        self.assertIn("restore(torch, trial, cp, key)", windows_source())
        self.assertIn("1 if probe else 40", windows_source())
        self.assertIn("adapt19.factory", windows_source())
        self.assertIn("sample", windows_source())


if __name__ == "__main__":
    unittest.main()
