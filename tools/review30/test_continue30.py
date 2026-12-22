import unittest
from continue30 import physical, scaled, torch
from td_product9 import VectorTD


class Scaling(unittest.TestCase):
    def test_reversible_and_differentiable(self):
        m = VectorTD()
        x = torch.tensor([[0.14, 0.2, 0.6]], dtype=torch.float64)
        free = torch.tensor([[True, False, True]])
        mu = torch.full((6,), 0.3, dtype=torch.float64)
        y = m(x, mu, free)
        y.sum().backward()
        grad = m.amplitude.grad.detach().clone()
        m.zero_grad(set_to_none=True)
        scaled(m)
        newer = m(x, mu, free)
        newer.sum().backward()
        torch.testing.assert_close(y, newer)
        torch.testing.assert_close(
            m.parametrizations.amplitude.original.grad, grad * 0.001
        )
        copy = physical(m)
        plain = VectorTD()
        plain.load_state_dict(copy.state_dict())
        torch.testing.assert_close(plain(x, mu, free), y)
        torch.testing.assert_close(m(x, mu, free), y)
