"""60 mm diameter tube under an inclined moving wall. Units mm, ms, kg, kN."""

from math import ceil, cos, radians

from .common import Model, parameters

PARAM_RANGES = {
    "thickness": (1.2, 2.0),
    "angle": (0.0, 30.0),  # degrees from horizontal
    "friction": (0.1, 0.3),  # tube self-contact
}

MASS_KG = 85.0
SPEED_M_S = 8.0


def rim_travel_mm(angle):
    # At x = -R the wall-normal shell offsets in Model.platen cancel.
    # Only the initial 0.25 mm of air projects onto the 200 mm Z stroke.
    return 200.0 + 0.25 / cos(radians(angle))


def end_time_ms(thickness, angle):
    """Conservative /RUN horizon. The measured wall KE determines the data endpoint."""
    # Pilot work/stroke at 8 m/s: 2720 J / 171 mm inclined and / 61 mm
    # axial. Scale the reference forces linearly with gauge for sizing only.
    mean_kn = 16 * thickness / 1.6 if angle else 44 * thickness / 1.2
    initial_j = 0.5 * MASS_KG * SPEED_M_S**2
    stroke = min(initial_j / mean_kn, rim_travel_mm(angle))
    # Twice stroke / initial speed for constant deceleration, with 60%
    # extra for the slower tail after a bending hinge forms. Retain at
    # least the previously qualified horizon and a final TH interval.
    estimate = 1.6 * 2 * stroke / SPEED_M_S
    return max(65 if angle else 24, ceil(estimate)) + 0.05


def generate(params, out_dir):
    p = parameters(params, PARAM_RANGES, "E02")
    model = Model("E02_round_tube_oblique", p)
    model.tube(round_section=True)
    model.platen(angle=p["angle"])
    # Isolate the wall-normal load from tangential dragging by the guide.
    # Use the same ideal smooth fixture for the axial and oblique cases.
    end_time = end_time_ms(p["thickness"], p["angle"])
    return model.write(out_dir, mass=MASS_KG, velocity=SPEED_M_S, end_time=end_time,
                       wall_friction=0.0)
