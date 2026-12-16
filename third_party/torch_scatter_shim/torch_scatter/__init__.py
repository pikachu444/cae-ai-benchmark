"""Pure-Torch scatter reductions for one-dimensional graph indices."""
from typing import Optional

import torch

__version__ = "2.1.2+shim"


def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = -1,
            out: Optional[torch.Tensor] = None, dim_size: Optional[int] = None,
            reduce: str = "sum") -> torch.Tensor:
    if index.ndim != 1 or index.numel() != src.size(dim):
        raise ValueError("Expected one index per source entry along dim")
    if dim_size is None:
        dim_size = out.size(dim) if out is not None else (int(index.max()) + 1 if index.numel() else 0)
    shape = list(src.shape)
    shape[dim] = dim_size
    view = [1] * src.ndim
    view[dim] = -1
    indices = index.view(view).expand_as(src)
    operation = {"add": "sum", "min": "amin", "max": "amax", "mul": "prod"}.get(reduce, reduce)
    res = src.new_full(shape, 1 if operation == "prod" else 0)
    res.scatter_reduce_(dim, indices, src, reduce=operation, include_self=False)
    if out is not None:
        out.copy_(res)
        return out
    return res


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "sum")


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "mean")


scatter_add = scatter_sum
