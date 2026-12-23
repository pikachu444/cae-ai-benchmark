"""Draw the extra small-angle E02 training designs.

The first E02 batch has seven training designs below 4 degrees, and every model misses the
validation designs there. The additions cover 0 to 5 degrees with one design per equal
interval. Gauge and friction keep the ranges of the first batch. The draw does not look at
validation or test designs.

    python extra_e02.py > extra_e02_designs.csv
"""

import csv
import json
import sys

import numpy as np

COUNT, SEED, FIRST_ID, MAX_ANGLE = 12, 20261224, 201, 5.0


def designs():
    rng = np.random.default_rng(SEED)

    def spread(low, high):
        return low + (rng.permutation(COUNT) + rng.random(COUNT)) / COUNT * (high - low)

    angle = (np.arange(COUNT) + rng.random(COUNT)) / COUNT * MAX_ANGLE
    thickness = spread(1.2, 2.0)
    friction = spread(0.1, 0.3)
    for i in range(COUNT):
        run_id = f"E02_{FIRST_ID + i:04d}"
        params = dict(
            run_id=run_id,
            angle=round(angle[i], 4),
            thickness=round(thickness[i], 4),
            friction=round(friction[i], 4),
            material="DP590",
            mass=85.0,
            velocity=8.0,
            wall_friction=0.0,
        )
        yield dict(
            run_id=run_id, example="E02_round_tube_oblique", split="train", params=json.dumps(params)
        )


if __name__ == "__main__":
    writer = csv.DictWriter(sys.stdout, ["run_id", "example", "split", "params"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(designs())
