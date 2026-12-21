"""CPU shape/gradient tests only. No optimizer steps, held-out outcomes or GPU submissions."""

import unittest
import torch
from types import SimpleNamespace
from shared16 import common, LOCAL, VARIABLES, Direct, Recurrent, vector_names
from nemo8.reference import standard, physical, relative
from crashbench.data.schema import PARAM_SCALES


def rest():
    x = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    return SimpleNamespace(
        coords=x,
        shells=torch.arange(8).reshape(2, 4),
        material_id=torch.tensor([1, 3]),
        part_id=torch.tensor([1, 2]),
        thickness=torch.tensor([1.25, 2.0]),
        node_part=torch.tensor([1] * 4 + [2] * 4),
        pairs=torch.tensor([[1, 4]]),
    )


def features():
    p = torch.arange(1.0, 20.0) / torch.tensor(list(PARAM_SCALES.values()))
    return common(
        rest(),
        p,
        torch.arange(8.0),
        torch.tensor([0] * 4 + [2] * 4),
        torch.ones(8, 3, dtype=torch.bool),
    )


def graph():
    x = torch.randn(128, 3) * 0.3
    edge = torch.arange(len(x))
    return x, torch.stack((edge, edge.roll(1)))


class TestChannels(unittest.TestCase):
    def test_scaling(self):
        p, a = features()
        torch.testing.assert_close(
            p[:19] * torch.tensor(list(PARAM_SCALES.values())), torch.arange(1.0, 20.0)
        )
        self.assertEqual(p[19:].tolist(), [1.25, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(len(vector_names("01")), len(p) + 7)
        stats = (p * 0.1, torch.ones_like(p) * 0.7)
        torch.testing.assert_close(physical(standard(p, stats), stats), p)

    def test_local(self):
        p, a = features()
        self.assertEqual(a.shape, (8, LOCAL))
        self.assertEqual(a[:, 0].tolist(), [1.25] * 4 + [2.0] * 4)
        self.assertEqual(a[:, 1:5].argmax(1).tolist(), [1] * 4 + [3] * 4)
        self.assertEqual(a[:, -4].sum(), 2.0)
        self.assertAlmostEqual(float(a[4, 5]), 0.04)

    def test_ar(self):
        x, e = graph()
        net = Recurrent(len(VARIABLES))
        p, l = features()
        p.requires_grad_()
        local = l.repeat(16, 1).requires_grad_()
        state = dict(
            current=x,
            previous=x - 0.01,
            reference=x,
            structural=e,
            type=torch.zeros(len(x), dtype=torch.long),
            design=p,
            rest=x,
            local=local,
            free=torch.ones_like(x, dtype=torch.bool),
            prescribed=x,
        )
        stats = {
            k: (torch.zeros(n), torch.ones(n))
            for k, n in dict(mesh=8, world=4, velocity=3, output=3).items()
        }
        y, _ = net.advance(state, stats)
        y.square().mean().backward()
        self.check_grad(p, local)

    def check_grad(self, p, l):
        for value in (p.grad, l.grad):
            self.assertTrue(value.isfinite().all())
            self.assertGreater(float(value.abs().sum()), 0.0)
        self.assertTrue((p.grad[:5].abs() > 0).all())
        self.assertGreater(float(l.grad[:, 0].abs().sum()), 0.0)
        self.assertGreater(float(l.grad[:, 1:5].abs().sum()), 0.0)

    def direct(self, name, solid=False):
        x, e = graph()
        p, l = features()
        if solid:
            p, l = p[:6], l[:, 1:5]
        p = p.clone().requires_grad_()
        l = l.repeat(16, 1).requires_grad_()
        h = 1 if solid else 20
        net = Direct(
            name, h, len(p), l.size(1), dict(aabb_min=[-2.0] * 3, aabb_max=[2.0] * 3)
        )
        kw = {}
        if name == "meshgraphnet":
            kw.update(edge_index=e, edge_attr=relative(x, e))
        if name == "geotransolver":
            kw.update(frame=1)

            def capture(module, args, kwargs):
                torch.testing.assert_close(kwargs["global_embedding"][0, 0], p)
                torch.testing.assert_close(kwargs["local_embedding"][0, :, 4:], l)
                self.seen = True

            net.net.register_forward_pre_hook(capture, with_kwargs=True)
        y = net(x, l, p, **kw)
        if name == "geotransolver":
            self.assertTrue(self.seen)
            self.assertEqual(y.shape, (len(x), 3))
        else:
            self.assertEqual(y.shape, (len(x), h, 3))
        y.square().mean().backward()
        self.check_grad(p, l)

    def test_mgn(self):
        self.direct("meshgraphnet")

    def test_transolver(self):
        self.direct("transolver")

    def test_fig(self):
        self.direct("figconvunet")

    def test_geo(self):
        self.direct("geotransolver")

    def test_static_geo(self):
        self.direct("geotransolver", True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(41)
    unittest.main(verbosity=2)
