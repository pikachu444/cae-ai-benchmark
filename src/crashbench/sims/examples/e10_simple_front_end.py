"""Full-width impact on a simplified seven-part front end. Units mm, ms, kg, kN."""

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters
from ..mesh.front import front_structure

PARAM_RANGES = {
    "bumper_thickness": (1.44, 2.16),  # nominal 1.8 mm, ±20% on each gauge
    "box_thickness": (0.88, 1.32),
    "cross_thickness": (1.6, 2.4),
    "rail_thickness": (1.44, 2.16),
    "dash_thickness": (1.6, 2.4),
    "velocity": (35 / 3.6, 56 / 3.6),  # km/h to mm/ms
    "mass": (120.0, 190.0),  # kg, see the crush-work estimate in CHANGELOG_chunk2
    "friction": (0.1, 0.3),
}


@register_example
class E10(Example):
    """Simple front end."""

    name = "E10_simple_front_end"
    param_space = ParamSpace("E10", PARAM_RANGES)
    mass = None
    velocity = None
    end_time = 36.05
    wall_friction = 0.0

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E10")
        model = front_structure(self.name, p, rails=True)
        return model
