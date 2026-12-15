import unittest
import torch
from torch import nn
from crashbench.models.lora import LoRALinear, apply_lora
from crashbench.models.crashtral_lite import CrashtralLite
from crashbench.data import CrashDataset
from tests.fixtures import fixture_index


class LoRATests(unittest.TestCase):
    def test_initial_identity_and_adapter_gradients(self):
        sample = CrashDataset(fixture_index()).sample(0, 1)
        model = CrashtralLite(checkpointing=False)
        args = sample.mesh, sample.params, sample.time
        with torch.no_grad():
            expected = model(*args)
        apply_lora(model)
        actual = model(*args)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        sum(value.square().mean() for value in actual.values()).backward()
        self.assertEqual(sum(isinstance(layer, LoRALinear) for layer in model.modules()), 24)
        for name, param in model.named_parameters():
            self.assertEqual(param.requires_grad, 'lora_' in name)
            self.assertEqual(param.grad is not None, param.requires_grad)

    def test_merge_round_trip(self):
        model = apply_lora(nn.Sequential(nn.Linear(4, 3)), rank=2, targets=['0'])
        layer = model[0]
        inputs = torch.randn(5, 4)
        original = layer.base.weight.clone()
        with torch.no_grad():
            layer.lora_b.normal_()
        expected = layer(inputs)
        layer.merge()
        layer.merge()
        torch.testing.assert_close(layer(inputs), expected)
        layer.unmerge()
        layer.unmerge()
        self.assertTrue(torch.equal(original, layer.base.weight))
        torch.testing.assert_close(layer(inputs), expected)
