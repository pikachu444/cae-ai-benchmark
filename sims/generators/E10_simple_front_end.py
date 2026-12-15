"""Full-width impact on a simplified seven-part front end. Units mm, ms, kg, kN."""

from .common import parameters
from .front import front_structure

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


def generate(params, out_dir):
    p = parameters(params, PARAM_RANGES, "E10")
    model = front_structure("E10_simple_front_end", p, rails=True)
    return model.write(out_dir, mass=p["mass"], velocity=p["velocity"], end_time=36.05,
                       wall_friction=0.0)
