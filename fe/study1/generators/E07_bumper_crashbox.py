"""Bumper, paired crash boxes and clamped back plate. Units mm, ms, kg, kN."""

from .common import parameters
from .front import front_structure

PARAM_RANGES = {
    "bumper_thickness": (1.4, 2.0),
    "box_thickness": (0.9, 1.3),
    "back_thickness": (1.8, 2.6),
    "offset": (0.0, 0.4),  # 0 = full barrier, 0.4 = 40% overlap
    "velocity": (8.0, 12.0),
    "friction": (0.1, 0.3),
}


def pilot_params(corner):
    return {"offset": 0.4 if corner == "high" else 0.0}


def generate(params, out_dir):
    p = parameters({"offset": 0.0, **params}, PARAM_RANGES, "E07")
    if p["offset"] not in (0.0, 0.4):
        raise ValueError("offset must be 0 (full width) or 0.4 (40% overlap)")
    model = front_structure("E07_bumper_crashbox", p, rails=False)
    # The smooth guided barrier imposes normal loading, even in the offset test.
    return model.write(out_dir, mass=34.0, velocity=p["velocity"], end_time=14.05,
                       wall_friction=0.0)
