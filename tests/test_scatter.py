import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from crashbench.models.baselines._scatter import _backend, fallback_scatter, physicsnemo_scatter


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

    def test_fallbacks_match_dense_incidence_matrix_and_gradients(self):
        # Include repeated destinations and empty nodes in both disjoint graphs.
        dest = torch.tensor([1, 0, 1, 3, 5, 3, 3, 5])
        incidence = torch.nn.functional.one_hot(dest, num_classes=7).T.float()
        edges = torch.linspace(-2, 3, 40).reshape(8, 5).requires_grad_()
        upstream = torch.linspace(-1, 1, 35).reshape(7, 5)
        selected = fallback_scatter()
        with patch.dict(sys.modules, {"torch_geometric.utils": None}):
            pure = fallback_scatter()
        for scatter in (selected, pure):
            for reduction in ("sum", "mean"):
                with self.subTest(backend=scatter.__module__, reduction=reduction):
                    matrix = incidence
                    if reduction == "mean":
                        matrix = matrix / matrix.sum(dim=1, keepdim=True).clamp_min(1)
                    result = scatter(edges, dest, dim=0, dim_size=7, reduce=reduction)
                    torch.testing.assert_close(result, matrix @ edges)
                    grad, = torch.autograd.grad(result, edges, upstream)
                    torch.testing.assert_close(grad, matrix.T @ upstream)
