"""Prespecified comparisons. Only scored RTX 3060 pilots enter this table."""

import math
from statistics import mean

EXAMPLES = ("E03", "E10")
ARMS = ("control", "global_z", "radii")


def names(seed):
    assert seed in (41, 42)
    return [(f"g27-{e}-{arm}-s{seed}", e, arm) for e in EXAMPLES for arm in ARMS]


def decide(scores):
    seeds = sorted(set(r["seed"] for r in scores))
    assert seeds in ([41], [41, 42]) and len(scores) == 6 * len(seeds)
    by = {}
    values = {}
    for seed in seeds:
        for ex in EXAMPLES:
            group = [r for r in scores if r["ex"] == ex and r["seed"] == seed]
            assert len(group) == 3 and {x["arm"] for x in group} == set(ARMS)
            for field in ("initial", "order", "cases"):
                assert len({x[field] for x in group}) == 1
            assert all(
                r["updates"] == 800
                and r["rate"] == 5e-5
                and r["machine"] == "RTX3060"
                and math.isfinite(r["case_pct"])
                and r["case_pct"] > 0
                for r in group
            )
            g = {x["arm"]: x["case_pct"] for x in group}
            values[seed, ex] = g
            by[seed, ex] = 100 * (1 - g["radii"] / g["control"])
    diffs = {}
    for ex in EXAMPLES:
        control = mean(values[s, ex]["control"] for s in seeds)
        radii = mean(values[s, ex]["radii"] for s in seeds)
        diffs[ex] = 100 * (1 - radii / control)
    if all(v >= 5 - 1e-12 for v in diffs.values()) and all(x > 0 for x in by.values()):
        decision = "adopt"
    elif len(seeds) == 1 and not all(v <= -5 + 1e-12 for v in diffs.values()):
        decision = "repeat"
    else:
        decision = "retain"
    return dict(
        decision=decision,
        delta_pct=diffs,
        per_seed={str(s): {e: by[s, e] for e in EXAMPLES} for s in seeds},
    )
