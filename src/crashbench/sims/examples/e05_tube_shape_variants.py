"""Tapered 200 mm crash box with a pressed groove. Units mm, ms, kg, kN."""

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters

PARAM_RANGES = {
    "taper_ratio": (0.80, 1.0),  # impact-end width / 50 mm base width
    "groove_depth": (1.0, 3.0),  # inward offset of each face, mm
    "groove_position": (12.0, 36.0),  # mm below the impact end
    "thickness": (1.2, 2.0),
    "friction": (0.1, 0.3),
}


@register_example
class E05(Example):
    """Tube shape variants."""

    name = "E05_tube_shape_variants"
    param_space = ParamSpace("E05", PARAM_RANGES)
    mass = 75.0
    velocity = 10.0
    end_time = 20.05

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E05")
        model = Model(self.name, p)
        model.tube(taper_ratio=p["taper_ratio"], groove_depth=p["groove_depth"],
                   groove_position=p["groove_position"])
        model.platen()
        return model
