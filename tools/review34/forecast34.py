"""Single-slot planning envelope. Never convert a hold, failed or missing result into success."""

from collections import Counter
from datetime import datetime, timedelta

from freeze34 import PLAN, SIGN
from guard34 import PC, C, V, rd
from handoff33 import GEO as GEO_PILOT
from handoff33 import KST, hourly

from context import rows, sha


def speed():
    controls = rows(GEO_PILOT / "validation.csv")

    def total(seed):
        hits = [r for r in controls if r["arm"] == "control" and int(r["seed"]) == seed]
        assert len(hits) == 2 and {r["ex"] for r in hits} == {"E03", "E10"}
        return sum(float(r["wall_s"]) for r in hits)

    return total(42) / total(41)


def envelope(specs, book, at, weights, sizes, factor, live=None, fe=2.5):
    assert len({(s["track"], s["ex"], s["model"]) for s in specs.values()}) == len(
        specs
    )
    stages = Counter()
    costs = Counter()
    queued = Counter()
    detail = []
    for k, s in specs.items():
        row = book["jobs"][k]
        assert s == row["spec"]
        if row["stage"] in ("verified", "investigate"):
            stages[row["stage"]] += 1
            continue
        if row["owner"] != "pc":
            assert row["owner"] == "k2"
            stages["k2"] += 1
            continue
        assert row["stage"] in ("fit", "training", "reserved")
        held = s["model"] in book.get("model_hold", {})
        stages["held" if held else "ready"] += 1
        fraction = 1
        if row["stage"] == "training":
            assert (
                live and live["key"] == k and live["state"]["run_id"] == row["run_id"]
            )
            fraction -= live["state"]["step"] / s["updates"]
            assert 0 <= fraction <= 1
        hours = hourly(s, weights, sizes) * fraction
        state = "held" if held else "ready"
        costs[state] += hours
        queued[s["track"]] += 1
        detail.append({"id": k, "status": state, "original_hours": hours})
    assert sum(stages.values()) == len(specs)

    def window(hours):
        def end(n):
            return (
                datetime.fromisoformat(at).astimezone(KST) + timedelta(hours=n + fe)
            ).isoformat(timespec="minutes")

        return {
            "regular_hours": hours,
            "limited_hours": hours * factor,
            "regular_end": end(hours),
            "limited_end": end(hours * factor),
        }

    return {
        "at": at,
        "counts": dict(stages),
        "by_track": dict(queued),
        "factor": factor,
        "fe_hours": fe,
        "runnable": window(costs["ready"]),
        "conditional": window(costs["ready"] + costs["held"]),
        "tasks": detail,
    }


def snapshot():
    plan = PLAN if SIGN.exists() else C / "roster.json"
    if SIGN.exists():
        assert sha(PLAN) == rd(SIGN)["roster"]
    live = rd(PC / "pc.json")
    return envelope(
        rd(plan),
        rd(PC / "owners.json"),
        live["at"],
        rd(PC / "summary.json")["forecast"]["per_update"],
        rd(V / "out/review22/mesh/sizes.json"),
        speed(),
        live,
    )
