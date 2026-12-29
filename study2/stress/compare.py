"""Check new solves against the displacement of the first study-2 solves.

    python compare.py OUTPUT REFERENCE table.csv

REFERENCE holds KEY.npz with displacement_mm [13,N,3] every 5 ms (first solves, laptop).
Test designs are only compared FE against FE; no model result is involved.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

FIELDS = (
    "key case split failed normal_termination t_ms energy hourglass part_hourglass step_drop negative_volume peak_kN "
    "displacement_tmax_mm von_mises_tmax_GPa von_mises_membrane_tmax_GPa plastic_strain_tmax solve_s deck result"
).split()
# Test designs stay sealed: their responses are left out of the table.
RESPONSES = {k for k in FIELDS if k.endswith(("_kN", "_mm", "_GPa"))} | {"plastic_strain_tmax"}


def at(times, values, t):
    """Linear interpolation between saved frames, as in the reference."""
    j = min(int(np.searchsorted(times, t)), len(times) - 1)
    i = max(j - 1, 0)
    if i == j:
        return values[j]
    a = min(1.0, (t - times[i]) / (times[j] - times[i]))
    return values[i] + a * (values[j] - values[i])


def difference(new, reference):
    """Largest relative L2 difference over the 5 ms instants (%) and largest nodal distance (mm)."""
    old = reference["displacement_mm"]
    times, values = new["time"], new["displacement"]
    share, distance = [], []
    for k in range(1, len(old)):
        gap = np.linalg.norm(at(times, values, 5.0 * k) - old[k], axis=1)
        share.append(100 * np.sqrt((gap**2).sum() / (old[k] ** 2).sum()))
        distance.append(gap.max())
    return max(share), max(distance)


def main():
    output, reference, table = map(Path, sys.argv[1:4])
    rows = []
    for path in sorted(output.glob("G0*.json")):
        report = json.loads(path.read_text())
        row = {k: report[k] for k in FIELDS} | dict(failed=" ".join(report["failed"]))
        if row["split"] not in ("train", "val"):
            row |= dict.fromkeys(RESPONSES, "")
        old = reference / (report["key"] + ".npz")
        if old.exists():
            share, distance = difference(np.load(output / old.name), np.load(old))
            row |= dict(difference_pct=round(share, 4), difference_mm=round(float(distance), 4))
        rows.append(row)
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, [*FIELDS, "difference_pct", "difference_mm"])
        writer.writeheader()
        writer.writerows(rows)
    known = [r for r in rows if "difference_pct" in r]
    print(
        len(rows),
        "designs,",
        sum(bool(r["failed"]) for r in rows),
        "failed the checks,",
        len(known),
        "compared",
    )
    for r in sorted(known, key=lambda r: -r["difference_pct"])[:8]:
        print(r["key"], r["split"], r["difference_pct"], "%", r["difference_mm"], "mm")


if __name__ == "__main__":
    main()
