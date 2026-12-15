"""Three-point impact on an open hat section. Units are mm, ms, kg and kN."""

from .base import Example, ParamSpace, register_example
from ..mesh import Model, parameters


PARAM_RANGES = {
    "thickness": (1.2, 1.8),
    "span": (320.0, 440.0),
    "velocity": (7.0, 10.0),
    "friction": (0.1, 0.3),
}


@register_example
class E03(Example):
    """Hat beam 3pt bend."""

    name = "E03_hat_beam_3pt_bend"
    param_space = ParamSpace("E03", PARAM_RANGES)
    mass = 7.5
    velocity = None
    end_time = 10.05

    def build(self, params: dict) -> Model:
        """Validate inputs and build the shell assembly without writing files."""
        """Place the two flanges over stationary cylinders and strike the crown."""
        p = parameters(params, self.param_space.ranges, "E03")
        model = Model(self.name, p)
        span = p["span"]
        height = 28.0
        # The free ends can slide inwards during bending without leaving the supports.
        model.hat(length=span + 2 * 48.0, crown=44.0, height=height, flange=16.0)

        # Cylinders are meshed at their midsurfaces, with 1 mm rigid shells.
        clearance = (p["thickness"] + 1.0) / 2
        striker_radius, support_radius = 20.0, 16.0
        model.cylinder(2, 0.0, height + clearance + 0.25 + striker_radius,
                       striker_radius, 100.0)
        for pid, x in ((3, -span / 2), (4, span / 2)):
            model.cylinder(pid, x, -clearance - 0.05 - support_radius,
                           support_radius, 100.0)

        return model
