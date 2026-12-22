"""Read-only forecast anchored just before the still-outstanding E08/E09 Crashtral session."""

import sys
import math
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base / d) for d in ("review19", "decision16", "review16")]
from reconcile16 import csv_checks
from gate16 import NEMO, EX, estimates, allocate, R
from schedule19 import B, PREVIOUS, CHECK, ADDED, schedule, inventory
from context import rd, rows

KST = timezone(timedelta(hours=9))


def forecast(scale=1.0):
    initial, active = PREVIOUS
    groups = schedule()
    config = rd(B / "released.json")
    *_, clock = csv_checks(config["basis"])
    cost = estimates()
    from collections import defaultdict

    pilots = defaultdict(list)
    for wave in config["basis"]:
        for row in rows(R / wave / "validation.csv"):
            pilots[row["model"], row["ex"]].append(
                float(row["seconds"]) + float(row["validation_s"])
            )
    factor = {m: median(median(clock[m, e]) / cost[m, e][0] for e in EX) for m in NEMO}

    def estimate(job):
        m, e = job["model"], job["ex"]
        if job["role"] == "pilot":
            # Estimate each 800-step rerun from the median measured pilot duration.
            return median(pilots[m, e])
        return cost[m, e][0] * factor.get(m, 1.0)

    full, _ = inventory()
    orig = Counter()
    for s in full:
        orig[s["model"]] += estimate(s) / 3600
    quota = rd(R / active / "before.json")
    tick = datetime.fromisoformat(quota["at"])
    progress = rd(R / active / "progress.json")
    if progress["state"] == "queued":
        tick = max(tick, datetime.fromisoformat(progress["at"]))
    remaining = quota["allowed_s"] - quota["used_s"]
    reset = datetime.fromisoformat(quota["reset"]).replace(tzinfo=timezone.utc)
    spent = rows(R / initial / "validation.csv")
    actual = sum(float(r["seconds"]) + float(r["validation_s"]) for r in spent) / 3600
    current = rd(R / active / "run.json")["config"]["plan"]
    result = []
    for name, (group, jobs) in [
        (active, ("dynamic", sum(current["slots"], []))),
        *groups.items(),
    ]:
        slots, loads = allocate(jobs, cost)
        if name == active:
            assert slots == current["slots"]
        margin = (
            2.6
            if group in ("side", "beam", "phone", "thermal", "housing")
            or name.endswith("-tube")
            else 1.85
        )
        need = min(42000, max(3600, math.ceil(max(loads) * margin + 1450))) + 90
        wait = 0
        if remaining < need or tick >= reset:
            wait = max(0, (reset - tick).total_seconds())
            tick = max(tick, reset)
            remaining = quota["allowed_s"]
            reset += timedelta(days=7)
        elapsed = [sum(map(estimate, q)) * scale for q in slots]
        wall = max(elapsed) + 180
        remaining -= wall
        tick += timedelta(seconds=wall + 120)
        result.append(
            (
                name,
                wait / 3600,
                sum(elapsed) / 3600,
                wall / 3600,
                tick.astimezone(KST).isoformat(timespec="minutes"),
            )
        )
    if scale == 1.0:
        print("Pre-run estimates", dict(orig))
        print(
            "102",
            sum(orig.values()),
            "new 42",
            sum(orig[m] for m in ADDED),
            "done 4",
            actual,
        )
        print(
            "98 remaining",
            sum(v[2] for v in result if v[0] != CHECK),
            "pilots",
            result[1][2],
            "charged hours",
            sum(v[3] for v in result),
        )
        for name, wait, hours, wall, eta in result:
            print(name, round(wait, 1), round(hours, 3), round(wall, 3), eta)
    print("scale", scale, "projected KST", result[-1][-1])


if __name__ == "__main__":
    for multiplier in (0.8, 1.0, 1.2):
        forecast(multiplier)
