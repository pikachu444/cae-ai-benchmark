import unittest
from equilibrium30 import compare, passed, reference, torch


class MockElastic:
    pressure = True
    free = torch.tensor([[True, True, True], [False, False, False]])

    def load(self, u):
        f = torch.zeros_like(u)
        f[0, 2] = 1 + u[0, 2]
        return f

    def residual(self, u):
        r = -self.load(u)
        r[0, 2] += 2 * u[0, 2]
        r[1, 2] -= 2 * u[0, 2]
        return r


class Balance(unittest.TestCase):
    def test_reaction_and_follower(self):
        u = torch.zeros(2, 3)
        u[0, 2] = 1
        stats = compare(MockElastic(), u, u, 1.0)
        self.assertTrue(passed(stats))
        self.assertEqual(stats["load_z_N"], 2.0)
        self.assertEqual(stats["balance"], 0.0)

    def test_both_checks(self):
        u = torch.zeros(2, 3)
        u[0, 2] = 1
        self.assertFalse(passed(compare(MockElastic(), u, u * 0, 1.0)))
        self.assertFalse(passed(compare(MockElastic(), u * 0, u * 0, 1.0)))

    def test_train_only(self):
        with self.assertRaises(AssertionError):
            reference("E9", None, "E9_test_0001")
