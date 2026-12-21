"""PhysicsNeMo 2.3 crash. R=examples/structural_mechanics/crash at 84ffe103. Inputs in one coordinate frame."""

import json
from pathlib import Path
import torch

SETTINGS = Path(__file__).resolve().parents[2] / "conf/nemo8.json"


def preset(name, future=None):
    """R conf/model/. Override only the series length for an explicitly adapted FE case."""
    cfg = json.loads(SETTINGS.read_text())["presets"][name]
    if future is not None:
        if type(future) != int or future <= 0 or "future" not in cfg:
            raise ValueError("unsupported horizon")
        cfg["future"] = future
        cfg["adaptation"] = "FE horizon"
        if cfg["mode"] == "oneshot":
            for key in ("out_channels", "out_dim", "output_dim"):
                if key in cfg["kwargs"]:
                    cfg["kwargs"][key] = 3 * future
    return cfg


def moments(traces, split):
    """R datapipe.py:545–617. One equal vote per train case, not pooled node moments."""
    if split != "train" or not traces:
        raise ValueError("training data required")
    flat = [x.double().reshape(-1, x.shape[-1]) for x in traces]
    if any(len(x) == 0 or not x.isfinite().all() for x in flat):
        raise ValueError("bad input")
    mean = torch.stack([x.mean(0) for x in flat]).mean(0)
    second = torch.stack([x.square().mean(0) for x in flat]).mean(0)
    return mean.float(), ((second - mean.square()).clamp_min(0) + 1e-8).sqrt().float()


def standard(x, stats):
    return (x - stats[0]) / (stats[1] + 1e-8)


def physical(x, stats):
    return stats[0] + x * (stats[1] + 1e-8)


def mesh_edges(cells, n, loops=True, welds=None):
    """R datapipe.py:967–987. Bidirectional unique ring, optional FE-specific weld ties."""
    edges = torch.stack([cells, cells.roll(-1, 1)], -1).reshape(-1, 2)
    if welds is not None and welds.numel():
        edges = torch.cat((edges, welds.reshape(-1, 2)))
    edges = edges[edges[:, 0] != edges[:, 1]]
    pairs = torch.cat((edges, edges.flip(1))).unique(dim=0).T.contiguous().long()
    if pairs.numel() and (pairs.min() < 0 or pairs.max() >= n):
        raise ValueError("edge out of range")
    return torch.cat((pairs, torch.arange(n, device=cells.device).repeat(2, 1)), 1) if loops else pairs


def relative(points, edges):
    """R datapipe.py:980–987. Physical source minus destination."""
    d = points[edges[0]] - points[edges[1]]
    return torch.cat((d, d.norm(dim=-1, keepdim=True)), -1)


def nodal(elements, values, n):
    """Project adaptation to R vtp_reader.py:144–188. Average incident cell values."""
    index = elements.flatten().long()
    counts = torch.bincount(index, minlength=n)
    if (counts == 0).any():
        raise ValueError("orphan nodes")
    expanded = values.reshape(len(elements), -1).repeat_interleave(elements.shape[1], dim=0)
    return values.new_zeros(n, expanded.size(1)).index_add_(0, index, expanded) / counts[:, None]


def statistics(records, split, dt):
    """R datapipe.py:545–617,989–1013. Positions [t,n,3], includes t=0; no future input."""
    if dt <= 0:
        raise ValueError("invalid dt")
    pos = [r["positions"] for r in records]
    if any(x.ndim != 3 or len(x) < 3 for x in pos):
        raise ValueError("trajectory required")
    sp = moments(pos, split)
    vel = [x.diff(dim=0) / dt / sp[1] for x in pos]
    acc = [x.diff(n=2, dim=0) / (dt * dt) / sp[1] for x in pos]
    return {
        "position": sp,
        "velocity": moments(vel, split),
        "acceleration": moments(acc, split),
        "thickness": moments([r["thickness"] for r in records], split),
        "edge": moments(
            [relative(standard(r["positions"][0], sp), r["edge_index"]) for r in records], split
        ),
    }


def future_label(j, steps):
    """R rollout.py:499–505. First future frame has label zero."""
    if not 1 <= j <= steps:
        raise ValueError("frame outside prediction window")
    return (j - 1) / steps


def valid_dofs(deformable, fixed):
    """Adaptation. Node mask [N] and prescribed DOFs [N,3], never broadcast across coordinates."""
    if (
        fixed.shape != (len(deformable), 3)
        or deformable.dtype != torch.bool
        or fixed.dtype != torch.bool
    ):
        raise ValueError("mask")
    keep = deformable[:, None] & ~fixed
    if not keep.any():
        raise ValueError("empty free set")
    return keep


def loss(pred, truth, *, free=None):
    """R metrics/losses.py:154–163. [N,F] or [N,T,3]. An optional free-DOF mask is an adaptation."""
    if pred.shape != truth.shape or pred.shape[-1] not in (3, 5):
        raise ValueError("incompatible target")
    error = (pred.float() - truth.float()).square()
    if free is not None:
        if (
            free.shape != (len(pred), 3)
            or error.shape[-1] != 3
            or free.dtype != torch.bool
            or not free.any()
        ):
            raise ValueError("DOFs")
        error = error.masked_select(free if pred.ndim == 2 else free[:, None, :])
    return error.mean()


def wu_car(pred, target, surface):
    """Wu, Car train.py:31–34. Both fields standardized using training moments only."""
    if pred.shape != target.shape or pred.shape[-1] != 4 or not surface.any():
        raise ValueError("Car targets")
    error = (pred - target).square()
    return error[:, :3].mean() + 0.5 * error[surface, 3].mean()


def wu_relative(pred, target):
    """Wu PDE utils/testloss.py. Sum of per-example relative L2 norms."""
    if pred.shape != target.shape:
        raise ValueError("shape")
    denom = target.flatten(1).norm(dim=-1)
    if (denom <= 0).any():
        raise ValueError("zero reference")
    return ((pred - target).flatten(1).norm(dim=-1) / denom).sum()


def fig_pressure_drag(pressure, drag, reference_pressure, reference_drag):
    """FIG DrivAer. Standardized surface pressure and drag each have weight one."""
    if pressure.shape != reference_pressure.shape or drag.shape != reference_drag.shape:
        raise ValueError("shape")
    return (pressure - reference_pressure).square().mean() + (drag - reference_drag).square().mean()
