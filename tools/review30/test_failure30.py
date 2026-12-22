from failure30 import np, decode
import unittest


class ExitCode(unittest.TestCase):
    def test_cycle_zero(self):
        a = np.zeros((4, 10))
        a[1, 9] = 0.99
        self.assertEqual(decode(-101, a)["trigger"], "self")
        a[2, 8] = 1.26
        self.assertEqual(decode(-102, a)["trigger"], "energy")

    def test_unrelated(self):
        with self.assertRaises(ValueError):
            decode(-2, np.zeros((2, 10)))
