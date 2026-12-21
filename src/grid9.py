"""Bounds of the initial standardized mesh coordinates provided to FIG, train split only."""

import torch


def train_bounds(coords, split, margin=0.05):
    if split != "train" or not coords or margin < 0:
        raise ValueError("train bounds")
    lower = torch.stack([x.amin(0) for x in coords]).amin(0)
    upper = torch.stack([x.amax(0) for x in coords]).amax(0)
    extent = upper - lower
    if lower.shape != (3,) or not (extent > 0).all() or not extent.isfinite().all():
        raise ValueError("invalid coordinates")
    return {
        "aabb_min": (lower - margin * extent).tolist(),
        "aabb_max": (upper + margin * extent).tolist(),
    }
