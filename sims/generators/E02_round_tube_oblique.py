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
    # Bound free travel to 176.4 mm, clear of the fixed rim 200 mm below.
    return model.write(out_dir, mass=85.0, velocity=8.0, end_time=22.05,
                       wall_friction=0.0)
