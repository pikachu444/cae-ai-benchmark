import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

from crashbench.data import CrashDataset, FIELDS, FieldStats
from tests.fixtures import fixture_index
from crashbench.train.common import build_model, load_config, rollout_loss, weighted_mse


CONFIG = Path("configs/train/specialist.yaml")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        cls.train = CrashDataset(fixture_index())
        cls.stats = FieldStats.fit(cls.train)
        cls.samples = [cls.train[0], CrashDataset(fixture_index(), "val")[0]]

    def test_fields_and_gradients(self):
        for name in ("crashtral_s", "crashtral_m", "meshgraphnet", "transolver",
                     "geotransolver", "figconvunet"):
            if not name.startswith("crashtral_") and not find_spec("physicsnemo"):
                continue
            with self.subTest(model=name):
                cfg = load_config(CONFIG, name)
                model = build_model(cfg, self.stats)
                count = sum(p.numel() for p in model.parameters())
                print(f"{name} {count:,} parameters", flush=True)
                low, high = (25, 30) if name == "crashtral_m" else (4.5, 10)
                self.assertTrue(low * 1e6 <= count <= high * 1e6)
                for sample in self.samples:
                    model.zero_grad(set_to_none=True)
                    out = model(sample.mesh, sample.params, sample.time)
                    self.assertEqual(set(out), set(FIELDS))
                    for field, tensor in out.items():
                        self.assertEqual(tensor.shape, sample.targets[field].shape)
                        self.assertTrue(tensor.isfinite().all())
                    target = self.stats.normalize(sample.targets)
                    weighted_mse(out, target, cfg["weights"]).backward()
                    grads = [p.grad for p in model.parameters() if p.grad is not None]
                    self.assertTrue(grads and all(g.isfinite().all() for g in grads))
                    self.assertTrue(any(g.abs().sum() > 0 for g in grads))
                del model, out, grads

    @unittest.skipUnless(find_spec("physicsnemo"), "optional PhysicsNeMo")
    def test_autoregressive_backward(self):
        cfg = load_config(CONFIG, "meshgraphnet_ar")
        model = build_model(cfg, self.stats)
        print("meshgraphnet_ar", sum(p.numel() for p in model.parameters()), flush=True)
        for first in (True, False):
            model.zero_grad(set_to_none=True)
            window = self.train.sample(0, slice(None))
            loss = rollout_loss(model, window, self.stats, cfg["weights"], first_frame=first)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(model.node_head.weight.grad.isfinite().all())
            self.assertGreater(model.node_head.weight.grad.abs().sum(), 0)
