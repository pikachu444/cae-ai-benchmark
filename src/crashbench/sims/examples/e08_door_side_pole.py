"""Door strip between two pillars under a transverse pole. Units mm, ms, kg, kN."""

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters


PARAM_RANGES = {
    "pole_x": (-45.0, 45.0),
    "beam_thickness": (1.1, 1.6),
    "panel_gap": (19.0, 23.0),  # clear distance between the skins at the beam
    "velocity": (9.0, 12.0),
    "friction": (0.1, 0.3),
}


@register_example
class E08(Example):
    """Door side pole."""

    name = "E08_door_side_pole"
    param_space = ParamSpace("E08", PARAM_RANGES)
    mass = 12.0
    velocity = None
    end_time = 8.05
    wall_friction = 0.0

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        p = parameters(params, self.param_space.ranges, "E08")
        model = Model(self.name, p)
        outer, inner, beam = 0.8, 1.0, p["beam_thickness"]

        def strip(pid, name, thickness, section):
            # The two ends of each sheet attach to the hinge and latch pillars.
            # Free edges in Y let the skins wrap around the hat during intrusion.
            model.part(pid, name, thickness)
            rows = [[model.node(pid, (x, y, z)) for x in range(-140, 141, 5)]
                    for y, z in section]
            model.grid(pid, rows)
            model.fixed.extend(row[i] for row in rows for i in (0, -1))

        across = range(-55, 56, 5)
        strip(1, "outer_panel", outer, [(y, 0) for y in across])
        radius = 25.0
        model.cylinder(2, p["pole_x"], radius + (1 + outer)/2 + 0.25, radius, 120)

        # Leave 4 mm of air above the crown. The second gap is the panel
        # clearance less these 4 mm and the full outside depth of the hat.
        crown = -(outer + beam)/2 - 4
        flange = crown - 10
        section = [(-25, flange), (-20, flange), (-15, flange), (-15, flange + 5)]
        section.extend((y, crown) for y in range(-15, 16, 5))
        section.extend([(15, flange + 5), (15, flange), (20, flange), (25, flange)])
        strip(3, "beam", beam, section)
        # Form two shallow returns outside the beam footprint. The pole can
        # bring the skins into direct contact here after the beam engages.
        depth = (outer + inner)/2 + p["panel_gap"]
        ys = [i * 55 / 13 for i in range(-13, 14)]
        strip(4, "inner_panel", inner,
              [(y, -depth + min(10, max(0, abs(y) - 30) / 2)) for y in ys])

        # A smooth guided pole applies normal load. Panel/beam slip is frictional.
        return model
