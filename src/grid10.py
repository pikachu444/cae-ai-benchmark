"""Fixed, validation-only boundary expansion. No new rate for an interior winner."""

import math
import statistics
from protocol7 import PILOT_EXAMPLES


def candidates(rates, wave):
    if wave not in (1, 2):
        raise ValueError("extension capped at two waves")
    return [
        dict(
            id=f"{model}-{ex}-w{wave}-{i}",
            role="lr",
            model=model,
            ex=ex,
            rate=rate,
            batch=1,
            seed=41,
            updates=800,
        )
        for model, grid in rates.items()
        for ex in PILOT_EXAMPLES
        for i, rate in enumerate(grid)
    ]


def assign(jobs, speeds):
    queues = [[], []]
    seconds = [0.0, 0.0]

    def cost(s):
        return s["updates"] * speeds[s["model"]][s["ex"]]

    for job in sorted(jobs, key=cost, reverse=True):
        i = seconds.index(min(seconds))
        queues[i].append(job)
        seconds[i] += cost(job)
    return queues


def select(plan, results):
    grouped = {}
    for r in plan["base"] + results:
        s = r["spec"]
        if s["role"] != "lr" or s["ex"] not in PILOT_EXAMPLES or s["updates"] != 800:
            raise ValueError("not a pilot")
        by_case = grouped.setdefault(s["model"], {}).setdefault(s["rate"], {})
        if s["ex"] in by_case:
            raise ValueError("duplicate")
        if r.get("failed_numeric"):
            value = None
        else:
            value = r["relative_pct"]
            if r["updates"] != 800 or not 0 < value < math.inf:
                raise ValueError("invalid metric")
        by_case[s["ex"]] = value
    selected = {}
    for name, grid in grouped.items():
        if not all(set(c) == set(PILOT_EXAMPLES) for c in grid.values()):
            raise ValueError("missing design")
        valid = [r for r in sorted(grid) if None not in grid[r].values()]
        minima = {e: min(grid[r][e] for r in valid) for e in PILOT_EXAMPLES}
        scores = {
            r: statistics.mean(math.log(grid[r][e] / minima[e]) for e in PILOT_EXAMPLES)
            for r in valid
        }
        best = min(valid, key=lambda r: (scores[r], r))
        more = (
            best / 2 if best == min(grid) else best * 2 if best == max(grid) else None
        )
        selected[name] = dict(
            rate=best,
            edge=more is not None,
            more=more,
            rates=sorted(grid),
            ratios=[math.exp(scores[r]) if r in scores else None for r in sorted(grid)],
            validation=[grid[r] for r in sorted(grid)],
        )
    return selected


def second(plan, first):
    if len(first) != 30 or sorted(x["spec"]["id"] for x in first) != sorted(
        s["id"] for q in plan["slots"] for s in q
    ):
        raise ValueError("first wave incomplete")
    pick = select(plan, first)
    rates = {
        n: [d["more"]] for n, d in pick.items() if d["edge"] and n in plan["extensions"]
    }
    return assign(candidates(rates, 2), plan["speeds"])
