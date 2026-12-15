"""60 mm diameter tube under an inclined moving wall. Units mm, ms, kg, kN."""

from .common import Model, parameters

PARAM_RANGES = {
    "thickness": (1.2, 2.0),
    "angle": (0.0, 30.0),  # degrees from horizontal
    "friction": (0.1, 0.3),  # tube self-contact
}


def generate(params, out_dir):
    p = parameters(params, PARAM_RANGES, "E02")
    model = Model("E02_round_tube_oblique", p)
    model.tube(round_section=True)
    model.platen(angle=p["angle"])
    # Isolate the wall-normal load from tangential dragging by the guide.
    # Use the same ideal smooth fixture for the axial and oblique cases.
    # Inclined loading sustains much lower reactions after the first hinge.
    # Check actual wall travel against the fixed rim in the pilot review.
    end_time = 65.05 if p["angle"] else 24.05
    return model.write(out_dir, mass=85.0, velocity=8.0, end_time=end_time,
                       wall_friction=0.0)
