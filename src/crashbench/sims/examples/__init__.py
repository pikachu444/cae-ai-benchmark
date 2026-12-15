"""Import built-in assemblies once to populate the shared registry."""
from .base import EXAMPLES, register_example
from .e01_square_tube_axial import E01
from .e02_round_tube_oblique import E02
from .e03_hat_beam_3pt_bend import E03
from .e04_plate_ball_impact import E04
from .e05_tube_shape_variants import E05
from .e06_double_hat_rail_welded import E06
from .e07_bumper_crashbox import E07
from .e08_door_side_pole import E08
from .e09_battery_underbody import E09
from .e10_simple_front_end import E10

__all__ = ["EXAMPLES", "register_example", "E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "E10"]
