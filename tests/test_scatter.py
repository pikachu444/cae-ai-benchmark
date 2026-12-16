import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from crashbench.models.baselines._scatter import _backend, physicsnemo_scatter


class ScatterTests(unittest.TestCase):
    def test_native_wheel_takes_priority(self):
        native = ModuleType("torch_scatter")
        native.scatter = object()
        with patch.dict(sys.modules, {"torch_scatter": native, "torch_geometric.utils": None}):
            self.assertIs(_backend(), native)

    def test_pyg_available_during_physicsnemo_import_only(self):
        pyg = ModuleType("torch_geometric.utils")
        pyg.scatter = object()
        versions = {"torch_geometric": "2.8.0"}
        version_check = SimpleNamespace(get_installed_version=versions.get)
        modules = {
            "torch_scatter": None,
            "torch_geometric.utils": pyg,
            "physicsnemo.core": SimpleNamespace(version_check=version_check),
        }
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ImportError, "unrelated"):
                with physicsnemo_scatter():
                    import torch_scatter

                    self.assertIs(torch_scatter.scatter, pyg.scatter)
                    self.assertEqual(version_check.get_installed_version("torch_geometric"), "2.8.0")
                    self.assertIsNotNone(version_check.get_installed_version("torch_scatter"))
                    result = torch_scatter.segment_csr(torch.tensor([1., 3., 5.]), torch.tensor([0, 2, 3]))
                    torch.testing.assert_close(result, torch.tensor([4., 5.]))
                    raise ImportError("unrelated")
            self.assertIsNone(sys.modules["torch_scatter"])
            self.assertIsNone(version_check.get_installed_version("torch_scatter"))

    def test_pure_torch_fallback_groups_edges_and_backpropagates(self):
        with patch.dict(sys.modules, {"torch_scatter": None, "torch_geometric.utils": None}):
            backend = _backend()
        edges = torch.tensor([[1., 2.], [3., 4.], [7., 8.]], requires_grad=True)
        dest = torch.tensor([0, 0, 2])
        mean = backend.scatter(edges, dest, dim=0, dim_size=4, reduce="mean")
        torch.testing.assert_close(mean, torch.tensor([[2., 3.], [0., 0.], [7., 8.], [0., 0.]]))
        mean.sum().backward()
        torch.testing.assert_close(edges.grad, torch.tensor([[.5, .5], [.5, .5], [1., 1.]]))
