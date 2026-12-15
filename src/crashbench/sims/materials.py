"""Illustrative quasi-static flow curves. Units mm, ms, kg, kN, GPa.

These engineering estimates are for the pilot study, not coupon fits. The
abscissa is effective plastic strain, the ordinate true flow stress. No
strain-rate scaling, damage or erosion law is assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable


@dataclass(frozen=True)
class Material:
    """Isotropic elastic properties and eight tabulated flow stresses."""
    density: float  # kg/mm^3
    young: float
    poisson: float
    stress: tuple[float, ...]


STRAIN = (0.0, 0.01, 0.03, 0.06, 0.10, 0.16, 0.30, 0.60)
MATERIALS = {
    "DP590": Material(7.85e-6, 210.0, 0.30,
                      (0.365, 0.430, 0.495, 0.550, 0.600, 0.665, 0.735, 0.820)),
    "Al6061-T6": Material(2.70e-6, 68.9, 0.33,
                          (0.276, 0.291, 0.306, 0.320, 0.332, 0.341, 0.355, 0.369)),
}


def material_cards(name: str, card: Callable) -> list[str]:
    """Use the eight inline EPS/ES pairs of *MAT_024 (Radioss LAW36)."""
    mat = MATERIALS[name]
    return [
        "*MAT_PIECEWISE_LINEAR_PLASTICITY",
        card(1, mat.density, mat.young, mat.poisson, mat.stress[0], 0, 0, 0),
        card(0, 0, 0, 0, 0),
        card(*STRAIN),
        card(*mat.stress),
    ]
