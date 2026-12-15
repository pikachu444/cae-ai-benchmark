"""Single-part pilot generators, in dataset order."""

from . import (
    E01_square_tube_axial, E02_round_tube_oblique, E03_hat_beam_3pt_bend,
    E04_plate_ball_impact, E05_tube_shape_variants,
)

EXAMPLES = {
    "E01": E01_square_tube_axial,
    "E02": E02_round_tube_oblique,
    "E03": E03_hat_beam_3pt_bend,
    "E04": E04_plate_ball_impact,
    "E05": E05_tube_shape_variants,
}
