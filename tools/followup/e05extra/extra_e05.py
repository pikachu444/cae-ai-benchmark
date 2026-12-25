"""Draw the 24 extra thick E05 training designs (thickness 1.8 to 2.0 mm).

Thickness: one design per equal interval. The other four variables: a Latin hypercube over the
ranges of the first batch. Of many random draws, keep the one whose closest pair is farthest apart,
counting the thick TRAINING designs we already have. Validation, test and ood rows are not read.

    python extra_e05.py INDEX > extra_e05_index.csv
"""

import csv
import json
import sys

import numpy as np

sys.path.insert(0, "fe/study1")
from generators.E05_tube_shape_variants import PARAM_RANGES

COUNT, SEED, FIRST_ID, LOW, HIGH, DRAWS = 24, 20261224, 201, 1.8, 2.0, 20000
NAMES = ["thickness", "taper_ratio", "groove_depth", "groove_position", "friction"]
BOX = np.array([(LOW, HIGH)] + [PARAM_RANGES[n] for n in NAMES[1:]])


def draw(train):
    """[24,5] designs in the unit box, spread from each other and from `train`."""
    rng = np.random.default_rng(SEED)
    best, chosen = -1, None
    for _ in range(DRAWS):
        x = np.stack([(rng.permutation(COUNT) + rng.random(COUNT)) / COUNT for _ in NAMES], 1)
        both = np.concatenate([x, train])
        d = np.linalg.norm(x[:, None] - both[None], axis=2)
        d[np.arange(COUNT), np.arange(COUNT)] = np.inf
        if d.min() > best:
            best, chosen = d.min(), x
    return chosen[chosen[:, 0].argsort()], best


if __name__ == "__main__":
    train = []
    with open(sys.argv[1], encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["example"].startswith("E05") and r["split"] == "train":
                p = json.loads(r["params"])
                if p["thickness"] > LOW:
                    train.append([p[n] for n in NAMES])
    train = (np.array(train) - BOX[:, 0]) / np.ptp(BOX, axis=1)
    x, gap = draw(train)
    print(len(train), "thick training designs, closest distance", round(gap, 3), file=sys.stderr)
    out = csv.DictWriter(sys.stdout, ["run_id", "example", "split", "params"], lineterminator="\n")
    out.writeheader()
    for i, row in enumerate(BOX[:, 0] + x * np.ptp(BOX, axis=1)):
        rid = f"E05_{FIRST_ID + i:04d}"
        p = dict(run_id=rid, material="DP590", **{n: round(float(v), 5) for n, v in zip(NAMES, row)},
                 mass=75.0, velocity=10.0, end_time=20.05)
        out.writerow(dict(run_id=rid, example="E05_tube_shape_variants", split="train", params=json.dumps(p)))
