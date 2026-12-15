"""60 mm diameter tube under an inclined moving wall. Units mm, ms, kg, kN."""

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters

PARAM_RANGES = {
    "thickness": (1.2, 2.0),
    "angle": (0.0, 30.0),  # degrees from horizontal
    "friction": (0.1, 0.3),  # tube self-contact
}


@register_example
class E02(Example):
    """Round tube oblique."""

    name = "E02_round_tube_oblique"
    param_space = ParamSpace("E02", PARAM_RANGES)
    mass = 85.0
    velocity = 8.0
    end_time = 65.05
    axial_end_time = 24.05
    wall_friction = 0.0

    def termination(self, params: dict) -> float:
        """Use the longer window only for oblique loading."""
        return self.end_time if params["angle"] else self.axial_end_time

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E02")
        model = Model(self.name, p)
        model.tube(round_section=True)
        model.platen(angle=p["angle"])
        # Isolate the wall-normal load from tangential dragging by the guide.
        # Use the same ideal smooth fixture for the axial and oblique cases.
        # Inclined loading sustains much lower reactions after the first hinge.
        # Check actual wall travel against the fixed rim in the pilot review.
        return model
