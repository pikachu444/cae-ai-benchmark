"""60 mm diameter tube under an inclined moving wall. Units mm, ms, kg, kN."""

from math import ceil, cos, radians

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters

PARAM_RANGES = {
    "thickness": (1.2, 2.0),
    "angle": (0.0, 30.0),  # degrees from horizontal
    "friction": (0.1, 0.3),  # tube self-contact
}

MASS_KG = 85.0
SPEED_M_S = 8.0


def rim_travel_mm(angle: float) -> float:
    """Wall travel to the fixed rim; only the initial 0.25 mm air gap projects onto the stroke."""
    return 200.0 + 0.25 / cos(radians(angle))


def end_time_ms(thickness: float, angle: float) -> float:
    """Conservative run horizon. The measured wall KE determines the data endpoint."""
    # Pilot work/stroke at 8 m/s: 2720 J / 171 mm inclined and / 61 mm axial.
    # Reference forces scale linearly with gauge for sizing only.
    mean_kn = 16 * thickness / 1.6 if angle else 44 * thickness / 1.2
    initial_j = 0.5 * MASS_KG * SPEED_M_S**2
    stroke = min(initial_j / mean_kn, rim_travel_mm(angle))
    # Twice stroke / initial speed for constant deceleration, plus 60% for the
    # slower tail after a hinge forms; keep the qualified minimum horizon.
    estimate = 1.6 * 2 * stroke / SPEED_M_S
    return max(65 if angle else 24, ceil(estimate)) + 0.05


@register_example
class E02(Example):
    """Round tube oblique."""

    name = "E02_round_tube_oblique"
    param_space = ParamSpace("E02", PARAM_RANGES)
    mass = MASS_KG
    velocity = SPEED_M_S
    end_time = 65.05
    wall_friction = 0.0

    def termination(self, params: dict) -> float:
        """Size the horizon from gauge and wall angle."""
        return end_time_ms(params["thickness"], params["angle"])

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E02")
        model = Model(self.name, p)
        model.tube(round_section=True)
        model.platen(angle=p["angle"])
        # Isolate the wall-normal load from tangential dragging by the guide.
        # Use the same ideal smooth fixture for the axial and oblique cases.
        return model
