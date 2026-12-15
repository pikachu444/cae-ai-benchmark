"""Axial crush of a spot-welded double hat. Units mm, ms, kg, kN."""

from math import ceil, cos, pi

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters


PARAM_RANGES = {
    "weld_pitch": (20.0, 60.0),
    "thickness_front": (1.1, 1.6),
    "thickness_rear": (1.0, 1.5),
    "velocity": (9.5, 13.5),
    "friction": (0.1, 0.3),
}


def _stations(length, pitch):
    """Center the weld pattern and mesh between spots for exact non-grid pitches."""
    intervals = int((length - 20) / pitch)
    margin = (length - intervals * pitch) / 2
    spots = [margin + i * pitch for i in range(intervals + 1)]
    levels = [0.0]
    for end in [*spots, length]:
        start = levels[-1]
        n = ceil((end - start) / 4.2)  # leave room for the bead's slope
        levels.extend(start + (end - start) * i / n for i in range(1, n))
        levels.append(end)
    return levels, spots


@register_example
class E06(Example):
    """Double hat rail welded."""

    name = "E06_double_hat_rail_welded"
    param_space = ParamSpace("E06", PARAM_RANGES)
    mass = 48.0
    velocity = None
    end_time = 16.05
    wall_friction = 0.0

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E06")
        model = Model(self.name, p)
        length = 140
        levels, spots = _stations(length, p["weld_pitch"])
        # Two 12 mm flanges, a 40 mm crown and 20 mm webs. The welds
        # are a mesh row in from the free edges of each mating flange.
        section = ([(x, 0) for x in range(-32, -20, 4)]
                   + [(-20, y) for y in range(0, 20, 4)]
                   + [(x, 20) for x in range(-20, 20, 4)]
                   + [(20, y) for y in range(20, 0, -4)]
                   + [(x, 0) for x in range(20, 33, 4)])
        halves = []
        for pid, name, side in ((1, "front", 1), (3, "rear", -1)):
            t = p[f"thickness_{name}"]
            model.part(pid, f"hat_{name}", t)
            rows = {}
            for z in levels:
                # A formed bead carries around both webs and the crown. Keep
                # the flange widths and the gap between mating sheets constant.
                d = min(1, abs(length - z - 16) / 12)
                bead = 0.7 * (1 + cos(pi * d))
                rows[z] = [model.node(pid, (x - bead * max(-1, min(1, x/20)),
                                            side * (y * (1 - bead/20) + (t + p["assembly_gap"])/2), z))
                           for x, y in section]
            model.fixed.extend(rows[0])
            model.grid(pid, list(rows.values())[::side])
            halves.append(rows)
        for z in spots:
            for i in (1, -2):
                model.weld(halves[0][z][i], halves[1][z][i])
        z = length + (1 + max(p["thickness_front"], p["thickness_rear"])) / 2 + 0.25
        model.grid(2, [[model.node(2, (x, y, z)) for x in range(-50, 51, 5)]
                       for y in range(-45, 46, 5)])
        return model
