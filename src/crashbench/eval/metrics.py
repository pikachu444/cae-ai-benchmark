from __future__ import annotations

import math
from torch import Tensor


METRICS = ("displacement_rmse_mm", "von_mises_rmse_GPa", "plastic_strain_rmse")
_MICROMETERS = {"m": 1_000_000, "mm": 1000, "um": 1, "µm": 1, "μm": 1}


def qoi_scale(displacement_unit: str, qoi_unit: str) -> float:
    """Convert a displacement component from its stored unit to the reporting unit."""
    for unit in (displacement_unit, qoi_unit):
        if unit not in _MICROMETERS:
            raise ValueError(f"unknown displacement unit {unit!r}, expected m, mm or um")
    return _MICROMETERS[displacement_unit] / _MICROMETERS[qoi_unit]


def static_errors(prediction: Tensor, target: Tensor, qoi: tuple[int, int], scale: float) -> dict:
    """Compute one physical field norm ratio and one absolute component error."""
    residual = prediction.double() - target
    norm = target.double().norm().item()
    return dict(relative_l2_displacement=residual.norm().item() / norm if norm else None,
                qoi_node=qoi[0], qoi_component=qoi[1],
                qoi_absolute_error=abs(residual[qoi].item()) * scale)


class Errors:
    """Pool squared physical errors and counts, including all three displacement axes."""

    def __init__(self) -> None:
        self.sums = [0.0] * 3
        self.counts = [0] * 3

    def add(self, squared: list[Tensor], masks: tuple | None = None) -> None:
        """Accumulate squared errors and observed counts, optionally per part."""
        for i, values in enumerate(squared):
            if masks is not None:
                values = values[masks[0 if i == 0 else 1]]
            self.sums[i] += values.sum().item()
            self.counts[i] += values.numel()

    def result(self) -> dict[str, float]:
        """Return physical root mean squared errors by field."""
        return {k: math.sqrt(s / n) for k, s, n in zip(METRICS, self.sums, self.counts)}


