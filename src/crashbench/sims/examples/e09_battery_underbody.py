"""Underbody tray with two thick-walled modules. Units mm, ms, kg, kN.

The underside faces +Z, so the guided bollard moves in the same -Z direction
as the other tools. The modules represent the structural envelopes only.
"""

import numpy as np

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters


PARAM_RANGES = {
    "impact_x": (-15.0, 15.0),
    "case_thickness": (1.2, 1.8),
    "module_gap": (0.15, 0.45),  # clear lateral gap between the modules
    "velocity": (7.0, 10.0),
    "friction": (0.1, 0.3),
}


def _box(model, pid, xs, ys, zs, *, tray=False):
    """Stitch outward-facing quadrilateral faces at their common edges."""
    axes = (xs, ys, zs)
    nodes = {}
    for axis, coords in enumerate(axes):
        # A cyclic permutation keeps the local (u, v, normal) basis right-handed.
        us, vs = axes[(axis + 1) % 3], axes[(axis + 2) % 3]
        for side in (0, -1):
            if tray and axis == 2 and side == 0:
                continue  # open top of pack, opposite the struck floor
            rows = []
            for v in vs:
                row = []
                for u in us:
                    point = (coords[side], u, v)
                    point = point[-axis:] + point[:-axis]
                    if point not in nodes:
                        nodes[point] = model.node(pid, point)
                    row.append(nodes[point])
                rows.append(row)
            model.grid(pid, rows if side == -1 else rows[::-1])
    return nodes


@register_example
class E09(Example):
    """Battery underbody."""

    name = "E09_battery_underbody"
    param_space = ParamSpace("E09", PARAM_RANGES)
    mass = 5.0
    velocity = None
    end_time = 6.05
    wall_friction = 0.0

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E09")
        model = Model(self.name, p)
        case, module, rail = p["case_thickness"], 2.5, 1.5
        model.part(1, "pack_case", case)
        # One extra 5 mm row keeps the shifted cross members inside the rim.
        rim = -60
        tray = _box(model, 1, range(-75, 76, 5), range(-50, 51, 5), range(rim, 1, 5),
                    tray=True)
        model.fixed.extend(nid for (_, _, z), nid in tray.items() if z == rim)
        radius = 25.0
        model.sphere(2, p["impact_x"], radius + (1 + case)/2 + 0.25, radius)

        # Inboard edges remain free to come into contact. Each enclosure is
        # mounted to the cross members at its outboard end.
        offset = (case + module)/2
        near = (module + p["module_gap"])/2
        far = 75 - offset - 0.3
        # Provide room for a local dent before the floor engages the stiff
        # inter-module seam, keeping the cross members inside the tray rim.
        face = -offset - 12.0  # clear floor-to-module distance after both shell offsets
        modules = {}
        for pid, side, name in ((3, -1, "module_left"), (4, 1, "module_right")):
            model.part(pid, name, module)
            xs = np.r_[np.linspace(near, 62.5, 14), np.linspace(62.5, far, 4)[1:]]
            modules[side] = _box(model, pid, xs if side > 0 else -xs[::-1],
                                 range(-40, 41, 5), np.linspace(face - 30, face, 7))

        # Closed rectangular cross members with clamped ends and 0.35 mm air
        # between their bearing faces and the two module backs.
        bearing = face - 30 - (module + rail)/2 - 0.35
        for pid, y, name in ((5, -25, "cross_front"), (6, 25, "cross_rear")):
            model.part(pid, name, rail)
            member = _box(model, pid, np.linspace(-72.5, 72.5, 30),
                          range(y - 10, y + 11, 5), np.linspace(bearing - 10, bearing, 3))
            model.fixed.extend(nid for (x, _, _), nid in member.items() if abs(x) == 72.5)
            for side, nodes in modules.items():
                x = side * 62.5
                model.weld(nodes[x, y, face - 30], member[x, y, bearing])

        return model
