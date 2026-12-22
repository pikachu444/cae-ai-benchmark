import unittest
from tdjoint28 import work, forces, torch


class UnitElastic:
    def __init__(self, load):
        self.free = torch.ones(1, 3, dtype=torch.bool)
        self.pressure = load

    def energy(self, x):
        return (x * x).sum() * 0.5

    def load(self, x):
        return x * 2


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.tensor(0.3, dtype=torch.float64))

    def forward(self, x, mu, free):
        return x * mu * self.factor


class Distributed(unittest.TestCase):
    def test_frozen_force(self):
        xi = torch.ones(1, 3, dtype=torch.float64)
        cases = [(UnitElastic(1), 2.0), (UnitElastic(None), 1.0)]
        model = Field()
        loads = forces(model, xi, cases)
        self.assertFalse(loads[0].requires_grad)
        self.assertIsNone(loads[1])
        work(model, xi, cases, loads, True)
        self.assertAlmostEqual(
            float(model.factor.grad), 3 * ((0.6 - 1.2) * 2 + 0.3) / 2, places=10
        )

    def test_shared_gradient_equals_difference(self):
        xi = torch.ones(1, 3, dtype=torch.float64)
        model = Field()
        cases = [(UnitElastic(None), 1.0), (UnitElastic(None), 2.0)]
        loads = forces(model, xi, cases)
        work(model, xi, cases, loads, True)
        with torch.no_grad():
            model.factor.add_(1.0e-6)
            a = work(model, xi, cases, loads, False)
            model.factor.sub_(2.0e-6)
            b = work(model, xi, cases, loads, False)
        self.assertAlmostEqual(
            float((a - b) / 2e-6), float(model.factor.grad), places=7
        )
