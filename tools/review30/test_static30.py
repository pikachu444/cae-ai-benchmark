from static30 import data, pressure
import unittest


class Check(unittest.TestCase):
    def test_lock(self):
        for k in ("E9_val_0000", "E9_test_0016", "E8_train_0000"):
            with self.assertRaises(AssertionError):
                data("E9", k)

    def test_original_load_not_updated(self):
        v = pressure("E9_train_0000")
        self.assertFalse(v["compatible"])
        self.assertGreater(v["relative_shift"], 0)
