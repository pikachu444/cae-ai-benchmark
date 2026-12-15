"""50 x 50 x 200 mm tube in axial impact. Units mm, ms, kg, kN."""

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters

PARAM_RANGES = {
    "thickness": (1.2, 2.0),
    "velocity": (8.0, 15.0),
    "mass": (50.0, 150.0),
    "friction": (0.1, 0.3),
}


@register_example
class E01(Example):
    """Square tube axial."""

    name = "E01_square_tube_axial"
    param_space = ParamSpace("E01", PARAM_RANGES)
    mass = None
    velocity = None
    end_time = 24.05

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E01")
        model = Model(self.name, p)
        # Small repeatable forming imperfection below the rim to seed the first fold.
        model.tube(groove_depth=0.3, groove_position=12)
        model.platen()
        return model
