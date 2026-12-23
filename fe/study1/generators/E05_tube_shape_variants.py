"""Tapered 200 mm crash box with a pressed groove. Units mm, ms, kg, kN."""

from .common import Model, parameters

PARAM_RANGES = {
    "taper_ratio": (0.80, 1.0),  # impact-end width / 50 mm base width
    "groove_depth": (1.0, 3.0),  # inward offset of each face, mm
    "groove_position": (12.0, 36.0),  # mm below the impact end
    "thickness": (1.2, 2.0),
    "friction": (0.1, 0.3),
}


def generate(params, out_dir):
    p = parameters(params, PARAM_RANGES, "E05")
    model = Model("E05_tube_shape_variants", p)
    model.tube(taper_ratio=p["taper_ratio"], groove_depth=p["groove_depth"],
               groove_position=p["groove_position"])
    model.platen()
    return model.write(out_dir, mass=75.0, velocity=10.0, end_time=20.05)
