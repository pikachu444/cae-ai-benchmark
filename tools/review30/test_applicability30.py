from applicability30 import topology, parts, cload, pin, dynamic, np
import unittest


class Applicability(unittest.TestCase):
    def test_pin(self):
        self.assertEqual(pin()["designs"], 14)

    def test_no_overlap(self):
        with self.assertRaises(ValueError):
            parts(3, np.array([[0, 1], [1, 2]]), np.array([1, 2]))

    def test_order(self):
        self.assertNotEqual(topology([0, 1], [2, 3]), topology([0, 1], [3, 2]))

    def test_guard(self):
        with self.assertRaises(AssertionError):
            dynamic({"split": "extra"})

    def test_pressure_sign(self):
        load = (
            "EDGE,1,3\nSYM,1,1\n*STEP\n*STATIC\n*CLOAD\n1,3,-1.0\n2,3,-1.0\n*END STEP"
        )
        self.assertEqual(cload(load), (-2.0, 2))
        with self.assertRaises(AssertionError):
            cload(load.replace("-1.0", "1.0"))
