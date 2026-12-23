"""50 x 50 x 200 mm tube in axial impact. Units mm, ms, kg, kN."""

from .common import Model, parameters

PARAM_RANGES = {
    "thickness": (1.2, 2.0),
    "velocity": (8.0, 15.0),
    "mass": (50.0, 150.0),
    "friction": (0.1, 0.3),
}


def generate(params, out_dir):
    p = parameters(params, PARAM_RANGES, "E01")
    model = Model("E01_square_tube_axial", p)
    # Small repeatable forming imperfection below the rim to seed the first fold.
    model.tube(groove_depth=0.3, groove_position=12)
    model.platen()
    return model.write(out_dir, mass=p["mass"], velocity=p["velocity"], end_time=24.05)
