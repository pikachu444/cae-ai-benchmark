"""Validation of input routes on real training meshes. Backprop only. No optimizer updates."""

from context import rd
from local16 import data, design, R
from shell16 import Shell16, frame, augment
from solid16 import Solid16
import unittest
import torch


def spec(ex, model):
    roster = rd(R / "roster.json")
    return next(
        s
        for wave in roster["waves"].values()
        for q in wave["slots"]
        for s in q
        if s["ex"] == ex and s["model"] == model
    )


class RealInput(unittest.TestCase):
    def shell(self, ex, model):
        run = Shell16(data(ex), spec(ex, model), "cpu", design(ex))
        a = run.case(run.meta["train"][0])
        q, rot = augment(frame(a, 4), run.aug, ex, run.cfg)
        q.targets.clear()
        q.params.requires_grad_()
        a["route"]["shared"].requires_grad_()
        pred = run.model(q, run.norm, a["route"], rot)
        u = run.norm.physical(pred, q.time)["displacement"]
        self.assertEqual(u.shape, a["mesh"].coords.shape)
        u.square().mean().backward()
        self.assertTrue(q.params.grad.isfinite().all())
        self.assertTrue((q.params.grad[:6].abs() > 0).all())
        self.assertGreater(float(a["route"]["shared"].grad.abs().sum()), 0)
        self.assertEqual(run.samples, 0)

    def test_crash_5m(self):
        self.shell("E03", "lite-5M")

    def test_crash_29m(self):
        self.shell("E07", "lite-29M")

    def test_crash_phase2(self):
        self.shell("01", "lite-5M")

    def test_direct(self):
        for m in ("meshgraphnet", "transolver", "geotransolver", "figconvunet"):
            with self.subTest(model=m):
                run = Shell16(
                    data("E03"),
                    dict(spec("E03", m), updates=800, role="pilot"),
                    "cpu",
                    {},
                )
                a = run.case(run.meta["train"][0])
                a["targets"] = {}
                values = run.inputs(a)
                values["design"].requires_grad_()
                values["local"].requires_grad_()
                pred = run.model(**values, frame=4 if run.tc else None)
                pred.square().mean().backward()
                self.assertTrue((values["design"].grad[:6].abs() > 0).all())
                self.assertGreater(float(values["local"].grad[:, :5].abs().sum()), 0)
                self.assertEqual(run.samples, 0)

    def test_static(self):
        for m in ("lite-5M", "geotransolver"):
            with self.subTest(model=m):
                run = Solid16(data("E8"), spec("E8", m), "cpu")
                pred, truth, mask = run.field(run.meta["train"][0], lambda: None)
                self.assertTrue(pred.isfinite().all() and mask.all())
                self.assertEqual(pred.shape, truth.shape)
                self.assertEqual(run.samples, 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
