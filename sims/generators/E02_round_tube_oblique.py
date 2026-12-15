"""60 mm diameter tube under an inclined moving wall. Units mm, ms, kg, kN."""

from .common import Model, parameters

PARAM_RANGES = {
    "thickness": (1.2, 2.0),
    "angle": (0.0, 30.0),  # degrees from horizontal
    "friction": (0.1, 0.3),
}


def generate(params, out_dir):
    p = parameters(params, PARAM_RANGES, "E02")
    model = Model("E02_round_tube_oblique", p)
    model.tube(round_section=True)
    model.platen(angle=p["angle"])
    return model.write(out_dir, mass=85.0, velocity=11.5, end_time=22.05)
