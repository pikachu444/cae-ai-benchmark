"""Fit field scales on training data only."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor
from .dataset import CrashDataset
from .schema import FIELDS


@dataclass
class FieldStats:
    """Per-component training means and safe standard deviations."""
    mean: dict[str, Tensor]
    std: dict[str, Tensor]

    @classmethod
    def fit(cls, data: CrashDataset) -> FieldStats:
        """Population moments across all nodes/shells and times, bounded read size."""
        if data.split != "train" or not data.runs:
            raise ValueError("statistics require a nonempty train split")
        first, second, count = ({k: 0 for k in FIELDS} for _ in range(3))
        for i in range(len(data)):
            for start in range(0, len(data.times(i)), 8):
                window = data.sample(i, slice(start, start + 8))
                for k, x in window.targets.items():
                    x = x.double().flatten(0, 1)
                    first[k] += x.sum(0)
                    second[k] += x.square().sum(0)
                    count[k] += len(x)
        mean = {k: first[k] / count[k] for k in FIELDS}
        std = {}
        for k in FIELDS:
            scale = (second[k] / count[k] - mean[k].square()).clamp_min(0).sqrt()
            std[k] = torch.where(scale > 1e-8, scale, 1.0).float()
        return cls({k: v.float() for k, v in mean.items()}, std)

    def to(self, device: torch.device | str) -> FieldStats:
        """Return a copy with tensors on the requested device."""
        return FieldStats(*({k: v.to(device) for k, v in x.items()} for x in (self.mean, self.std)))

    def normalize(self, targets: dict[str, Tensor]) -> dict[str, Tensor]:
        """Map physical training targets to standardized units."""
        return {k: (targets[k] - self.mean[k]) / self.std[k] for k in FIELDS}

    def physical(self, outputs: dict[str, Tensor]) -> dict[str, Tensor]:
        """Invert normalization in single precision."""
        return {k: outputs[k].float() * self.std[k] + self.mean[k] for k in FIELDS}
