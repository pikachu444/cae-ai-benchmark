"""Guided ball impact on a clamped 300 mm square plate. Units are mm, ms, kg and kN."""

from .common import Model, parameters


PARAM_RANGES = {
    "thickness": (1.2, 1.8),
    "diameter": (50.0, 80.0),
    "velocity": (8.0, 12.0),
    "offset": (0.0, 45.0),
    "friction": (0.1, 0.3),
}


def generate(params, out_dir):
    """Shift the strike along +X while keeping the plate perimeter clamped."""
    p = parameters(params, PARAM_RANGES, "E04")
    model = Model("E04_plate_ball_impact", p)
    model.fixed.extend(model.plate(300.0))

    # The spherical shell represents the nose of a 3 kg guided drop weight.
    # Leave 0.25 mm of air after accounting for both shell half-thicknesses.
    radius = p["diameter"] / 2
    z = radius + (p["thickness"] + 1.0) / 2 + 0.25
    model.sphere(2, p["offset"], z, radius)
    return model.write(out_dir, mass=3.0, velocity=p["velocity"], end_time=6.05)
