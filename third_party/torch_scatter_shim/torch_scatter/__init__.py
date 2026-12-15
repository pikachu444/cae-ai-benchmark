"""Minimal torch_scatter replacement.

Only ``scatter`` (sum/add/mean/min/max/mul) is provided, which is all that
PhysicsNeMo MeshGraphNet uses. It delegates to torch_geometric.utils.scatter,
which is implemented with native torch scatter_reduce/index_add (GPU-capable).
"""
from typing import Optional

import torch
from torch_geometric.utils import scatter as _pyg_scatter

__version__ = "2.1.2+shim"


def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = -1,
            out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None,
            reduce: str = "sum") -> torch.Tensor:
    if reduce == "add":
        reduce = "sum"
    res = _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
    if out is not None:
        out.copy_(res)
        return out
    return res


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "sum")


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "mean")


scatter_add = scatter_sum
