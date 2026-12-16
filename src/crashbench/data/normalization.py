"""Fit field scales on training data only."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor
from .dataset import CrashDataset
from .schema import Sample


@dataclass
class FieldStats:
    """Per-component training means and safe standard deviations."""
    mean: dict[str, Tensor]
    std: dict[str, Tensor]
    param_names: tuple[str, ...] = ()
    param_mean: Tensor | None = None
    param_std: Tensor | None = None

    @classmethod
    def fit(cls, data: CrashDataset) -> FieldStats:
        """Population moments across all nodes/shells and times, bounded read size."""
        if data.split != "train" or not data.runs:
            raise ValueError("statistics require a nonempty train split")
        first, second, count = {}, {}, {}
        params = []
        names = None
        for i in range(len(data)):
            for start in range(0, len(data.times(i)), 8):
                window = data.sample(i, slice(start, start + 8))
                if names is None:
                    names = window.mesh.param_names
                elif window.mesh.param_names != names:
                    raise ValueError(f"inconsistent parameter names in {data.runs[i].name}")
                if names and start == 0:
                    params.append(window.params)
                for k, x in window.targets.items():
                    x = x.double().flatten(0, 1)
                    first[k] = first.get(k, 0) + x.sum(0)
                    second[k] = second.get(k, 0) + x.square().sum(0)
                    count[k] = count.get(k, 0) + len(x)
        mean = {k: first[k] / count[k] for k in count}
        std = {}
        for k in count:
            scale = (second[k] / count[k] - mean[k].square()).clamp_min(0).sqrt()
            std[k] = torch.where(scale > 1e-8, scale, 1.0).float()
        param_mean = param_std = None
        if params:
            # Each run contributes exactly once, irrespective of its node count.
            scale, center = torch.std_mean(torch.stack(params).double(), dim=0, correction=0)
            param_mean = center.float()
            param_std = torch.where(scale > 0, scale, 1.0).float()
        return cls({k: v.float() for k, v in mean.items()}, std, names, param_mean, param_std)

    def to(self, device: torch.device | str) -> FieldStats:
        """Return a copy with tensors on the requested device."""
        return FieldStats({k: v.to(device) for k, v in self.mean.items()},
                          {k: v.to(device) for k, v in self.std.items()}, self.param_names,
                          self.param_mean.to(device) if self.param_mean is not None else None,
                          self.param_std.to(device) if self.param_std is not None else None)

    def normalize_params(self, sample: Sample) -> Tensor:
        """Apply the training parameter order and scale to each static query."""
        if sample.mesh.param_names != self.param_names:
            raise ValueError(f"expected parameter names {self.param_names}, got {sample.mesh.param_names}")
        if not self.param_names:
            return sample.params
        return (sample.params - self.param_mean) / self.param_std

    def normalize(self, targets: dict[str, Tensor]) -> dict[str, Tensor]:
        """Map physical training targets to standardized units."""
        return {k: (targets[k] - self.mean[k]) / self.std[k] for k in self.mean}

    def physical(self, outputs: dict[str, Tensor]) -> dict[str, Tensor]:
        """Invert normalization in single precision."""
        return {k: outputs[k].float() * self.std[k] + self.mean[k] for k in self.mean}
