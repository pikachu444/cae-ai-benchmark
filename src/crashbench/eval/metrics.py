from __future__ import annotations

import math
from torch import Tensor


METRICS = ("displacement_rmse_mm", "von_mises_rmse_GPa", "plastic_strain_rmse")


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


