"""Choose which 57 of the 81 E05 training designs up to 1.8 mm stay in condition A.

Thin out where the designs are densest: take the closest pair, drop the one that is also closer to
its next neighbour, repeat 24 times. Only the five inputs of the training designs are used, no
errors and no validation design. Nothing is deleted, this is only a list.

    python keep57.py ../v2/conf/index.csv     writes conditions.json
"""

import csv
import json
import sys

import numpy as np

NAMES = ["thickness", "taper_ratio", "groove_depth", "groove_position", "friction"]
LOW = np.array([1.2, 0.8, 1, 12, 0.1])
SPAN = np.array([0.8, 0.2, 2, 24, 0.2])
with open(sys.argv[1], encoding="utf-8-sig") as f:
    train = {r["run_id"]: json.loads(r["params"]) for r in csv.DictReader(f)
             if r["example"].startswith("E05") and r["split"] == "train"}
with open("extra_e05_index.csv") as f:
    extra = [r["run_id"] for r in csv.DictReader(f)]
thick = [k for k, p in train.items() if p["thickness"] > 1.8]
thin = [k for k, p in train.items() if p["thickness"] <= 1.8]
assert (len(thick), len(thin), len(extra)) == (23, 81, 24)
x = (np.array([[train[k][n] for n in NAMES] for k in thin]) - LOW) / SPAN
d = np.linalg.norm(x[:, None] - x[None], axis=2)
np.fill_diagonal(d, np.inf)
alive = np.ones(len(thin), bool)
for _ in range(24):
    e = np.where(alive[:, None] & alive[None], d, np.inf)
    i, j = np.unravel_index(e.argmin(), e.shape)
    alive[i if np.sort(e[i])[1] < np.sort(e[j])[1] else j] = False
kept = [k for k, a in zip(thin, alive) if a]
dropped = [k for k, a in zip(thin, alive) if not a]
assert len(kept) == 57 and len(dropped) == 24
both = dict(A=sorted(thick + kept) + extra, B=list(train) + extra)
assert (len(both["A"]), len(both["B"])) == (104, 128)
with open("conditions.json", "w") as f:
    json.dump(dict(both, dropped=dropped), f, indent=1)

show = lambda a: np.histogram(a, 6, (0, 1))[0].tolist()  # noqa: E731
print("closest pair before", d.min().round(3), "after", d[alive][:, alive].min().round(3))
print("largest gap from a dropped design to a kept one", d[~alive][:, alive].min(1).max().round(3))
for c, n in enumerate(NAMES):
    print(f"{n:16s} six equal bins before {show(x[:, c])} after {show(x[alive, c])}",
          "range", (LOW + SPAN * x[alive].min(0))[c].round(3), (LOW + SPAN * x[alive].max(0))[c].round(3))
