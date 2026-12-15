"""Pilot generators, in dataset order."""

from . import (
    E01_square_tube_axial, E02_round_tube_oblique, E03_hat_beam_3pt_bend,
    E04_plate_ball_impact, E05_tube_shape_variants, E06_double_hat_rail_welded,
    E07_bumper_crashbox, E08_door_side_pole, E09_battery_underbody, E10_simple_front_end,
)

EXAMPLES = {
    "E01": E01_square_tube_axial,
    "E02": E02_round_tube_oblique,
    "E03": E03_hat_beam_3pt_bend,
    "E04": E04_plate_ball_impact,
    "E05": E05_tube_shape_variants,
    "E06": E06_double_hat_rail_welded,
    "E07": E07_bumper_crashbox,
    "E08": E08_door_side_pole,
    "E09": E09_battery_underbody,
    "E10": E10_simple_front_end,
}


def pilot_id(code, corner):
    # Keep the original 42 kg E10 decks and results at their native paths.
    return f"E10_rail_{corner}" if code == "E10" else f"{code}_{corner}"
