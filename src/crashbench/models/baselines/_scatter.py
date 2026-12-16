"""Select a scatter backend lazily when importing PhysicsNeMo graph models."""
import sys
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from types import ModuleType

import torch


def _segment_csr(src, indptr, reduce="sum"):
    # FIGConv's PointFeatureConv groups edges by query via 1-D CSR offsets.
    return torch.segment_reduce(src, reduce, offsets=indptr)


def fallback_scatter():
    """Select the vectorized reduction also measured by the scatter benchmark.

    PhysicsNeMo supplies dim_size=nfeat.shape[0], so neither backend has to
    read the largest destination index back from the GPU.
    """
    try:
        from torch_geometric.utils import scatter
    except (ImportError, OSError):
        try:
            from torch_scatter_shim.torch_scatter import scatter
        except ModuleNotFoundError:
            # Running from the checkout with PYTHONPATH=src.
            from third_party.torch_scatter_shim.torch_scatter import scatter
    return scatter


def _backend():
    try:
        import torch_scatter

        if not getattr(torch_scatter, "__version__", "").endswith("+shim"):
            return torch_scatter
    except (ImportError, OSError):
        pass

    backend = ModuleType("torch_scatter")
    backend.__spec__ = ModuleSpec(backend.__name__, loader=None)
    backend.scatter = fallback_scatter()
    backend.segment_csr = _segment_csr
    return backend


@contextmanager
def physicsnemo_scatter():
    """Expose fallback reductions only while PhysicsNeMo 2.3 binds its imports."""
    backend = _backend()
    if backend is sys.modules.get("torch_scatter"):
        yield
        return

    from physicsnemo.core import version_check

    # Both gnn_layers.graph_types and figconvnet.components.reductions gate
    # their imports on distribution metadata, even for an in-memory backend.
    installed_version = version_check.get_installed_version

    def backend_version(distribution_name):
        if distribution_name == "torch_scatter":
            return "0.0.0"  # Satisfy only the presence check.
        return installed_version(distribution_name)

    missing = object()
    previous = sys.modules.get("torch_scatter", missing)
    try:
        sys.modules["torch_scatter"] = backend
        version_check.get_installed_version = backend_version
        yield
    finally:
        version_check.get_installed_version = installed_version
        if previous is missing:
            sys.modules.pop("torch_scatter", None)
        else:
            sys.modules["torch_scatter"] = previous
