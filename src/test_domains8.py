"""Author references and adapted FE paths. CPU only."""

import unittest
import torch
from nemo8.domains import (
    WuCar,
    point_scaler,
    car_optimizer,
    geo_biw,
    biw_positions,
    geo_ratio,
    crash_rollout_loss,
    static_edges,
    StaticMGN,
    static_stats,
    fig_drivaer,
)
from nemo8.reference import standard, moments, relative
from budget8 import count


class Domains(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def test_wu(self):
        net = WuCar()
        data = torch.rand(23, 7)
        stats = point_scaler([data[:4], data[4:]], "train")
        y = net(standard(data, stats))
        self.assertEqual(y.shape, (23, 4))
        y.sum().backward()
        self.assertGreater(net.placeholder.grad.norm(), 0)
        self.assertEqual(car_optimizer(net, 19)[1].total_steps, 4000)
        with self.assertRaises(ValueError):
            net(data[:, :5])

    def test_fig_reference(self):
        with torch.device("meta"):
            m = fig_drivaer()
        self.assertGreater(sum(p.numel() for p in m.parameters()), 0)

    def test_biw(self):
        x = torch.rand(35, 3)
        y = biw_positions(geo_biw(), x, torch.rand(35, 1))
        self.assertEqual(y.shape, (35, 25, 3))
        p = [torch.tensor([0.0]), torch.tensor([3.0])]
        t = [torch.tensor([1.0]), torch.tensor([3.0])]
        self.assertEqual(geo_ratio(p, t).item(), 0.25)

    def test_rollout_sum(self):
        x = torch.ones(3, 10, 3, requires_grad=True)
        args = x, x.detach() * 0, (torch.zeros(3), torch.ones(3))
        self.assertEqual(float(crash_rollout_loss(*args, "nabian_sum").detach()), 90.0)
        out = crash_rollout_loss(*args)
        out.backward()
        self.assertTrue(x.grad.min() > 0)

    def test_static(self):
        x = torch.rand(10, 3)
        edges = static_edges(torch.arange(10)[None], 10)
        self.assertEqual(edges.shape, (2, 34))
        features = torch.rand(10, 4)
        fixed = torch.zeros(10, 3, dtype=torch.bool)
        fixed[:2] = True
        body = torch.ones(10, dtype=torch.bool)
        truth = torch.rand_like(x)
        truth[:2] = 100.0
        stats = static_stats([truth], [body], [fixed], "train")
        self.assertLess(float(stats[0].max()), 1)
        model = StaticMGN(4)
        pred = model(x, features, fixed, edges, moments([relative(x, edges)], "train"))
        obj = model.objective(pred, truth, stats, body, fixed)
        obj.backward()
        self.assertTrue(torch.isfinite(obj))
        torch.testing.assert_close(
            model.decode(pred, stats, fixed, torch.zeros_like(x))[:2], torch.zeros(2, 3)
        )

    def test_budget(self):
        info, items = count()
        self.assertEqual(len(items), 165)
        self.assertIsNone(info["final_N"])


if __name__ == "__main__":
    unittest.main()
