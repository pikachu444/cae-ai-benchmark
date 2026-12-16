"""Compare fp32 training gradients and verify the scope of MGN recomputation."""
from importlib.util import find_spec
import unittest

import torch

from crashbench.data import CrashDataset, FieldStats
from crashbench.train.batching import Batch, Queries, training_loss
from crashbench.train.common import build_model, load_config
from tests.fixtures import fixture_index


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = CrashDataset(fixture_index())
        cls.stats = FieldStats.fit(cls.data)

    def check_gradients(self, name):
        cfg = load_config("configs/train/specialist.yaml", name)
        cfg.update(ar_frame_stride=1, rollout_steps=2)
        batch = Batch([Queries(self.data, cfg)[0, 0]])
        plain = build_model(dict(cfg, checkpointing=False), self.stats)
        checked = build_model(dict(cfg, checkpointing=True), self.stats)
        checked.load_state_dict(plain.state_dict())

        def backward(model, enabled):
            # Also exercise restoration of the training policy after validation.
            model.eval().train()
            calls = []
            if name.startswith("meshgraphnet"):
                for label, layer in (("encoder", model.net.node_encoder),
                                     ("processor", model.net.processor.processor_layers[0])):
                    layer.register_forward_pre_hook(lambda *args, label=label: calls.append(label))
            torch.random.default_generator.manual_seed(17)
            loss = training_loss(model, batch, self.stats, cfg)
            loss.backward()
            if name.startswith("meshgraphnet"):
                steps = 2 if name.endswith("_ar") else 1
                self.assertEqual(calls.count("encoder"), steps)
                self.assertEqual(calls.count("processor"), steps * (2 if enabled else 1))
            return loss.detach(), {key: p.grad for key, p in model.named_parameters() if p.grad is not None}

        expected = backward(plain, False)
        actual = backward(checked, True)
        self.assertTrue(expected[1])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_crashtral(self):
        self.check_gradients("crashtral_s")

    @unittest.skipUnless(find_spec("physicsnemo"), "optional PhysicsNeMo")
    def test_native_backbones(self):
        for name in ("meshgraphnet", "meshgraphnet_ar", "transolver", "geotransolver", "figconvunet"):
            with self.subTest(model=name):
                self.check_gradients(name)
