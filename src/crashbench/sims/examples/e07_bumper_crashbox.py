"""Bumper, paired crash boxes and clamped back plate. Units mm, ms, kg, kN."""
from __future__ import annotations

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters
from ..mesh.front import front_structure

PARAM_RANGES = {
    "bumper_thickness": (1.4, 2.0),
    "box_thickness": (0.9, 1.3),
    "back_thickness": (1.8, 2.6),
    "offset": (0.0, 0.4),  # 0 = full barrier, 0.4 = 40% overlap
    "velocity": (8.0, 12.0),
    "friction": (0.1, 0.3),
}


def pilot_params(corner: str) -> dict:
    """Choose the categorical barrier overlap for a pilot corner."""
    return {"offset": 0.4 if corner == "high" else 0.0}


@register_example
class E07(Example):
    """Bumper crashbox."""

    name = "E07_bumper_crashbox"
    param_space = ParamSpace("E07", PARAM_RANGES)
    mass = 34.0
    velocity = None
    end_time = 14.05
    wall_friction = 0.0
    pilot_params = staticmethod(pilot_params)

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters({"offset": 0.0, **params}, self.param_space.ranges, "E07")
        if p["offset"] not in (0.0, 0.4):
            raise ValueError("offset must be 0 (full width) or 0.4 (40% overlap)")
        model = front_structure(self.name, p, rails=False)
        # The smooth guided barrier imposes normal loading, even in the offset test.
        return model
