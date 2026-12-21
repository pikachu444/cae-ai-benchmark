"""Closed-world assignment. No main-training or evaluation loader."""

from protocol7 import select_rate, budget
from statistics import mean
import math


def slots(policy, speeds, last=False):
    candidates = []
    for name in policy["audit_complete"]:
        assert budget(policy, name, True) == (800, 1)
        for ex in policy["lr"]["examples"]:
            for k, m in enumerate(policy["lr"]["multipliers"]):
                candidates.append(
                    dict(
                        id=f"{name}-{ex}-{k}",
                        model=name,
                        ex=ex,
                        rate=policy["lr"]["anchors"][name] * m,
                        role="lr",
                        updates=800,
                        seed=41,
                        batch=1,
                    )
                )
    assert len(candidates) == len({c["id"] for c in candidates}) == 63
    # LPT assignment; keep the three rates for one experiment in the same device when possible.
    queues = [[], []]
    time = [0.0, 0.0]

    def cost(c):
        k = (c["model"], c["ex"])
        return speeds[k] * 800

    by_group = [candidates[i : i + 3] for i in range(0, len(candidates), 3)]
    for group in sorted(
        by_group,
        key=lambda g: (last and g[0]["model"] == "meshgraphnet_ar", -cost(g[0])),
    ):
        i = time.index(min(time))
        queues[i].extend(group)
        time[i] += sum(map(cost, group))
    return queues, time


def choose(policy, observations):
    output = {}
    for model in policy["audit_complete"]:
        grid = [policy["lr"]["anchors"][model] * f for f in policy["lr"]["multipliers"]]
        scores = {ex: {} for ex in policy["lr"]["examples"]}
        for entry in observations:
            job = entry["spec"]
            if job["model"] != model or job["role"] != "lr":
                continue
            group = scores[job["ex"]]
            if job["rate"] in group or entry["updates"] != 800:
                raise ValueError("duplicate/short")
            group[job["rate"]] = entry["relative_pct"]
        rate = select_rate(scores, grid)
        geo = [
            math.exp(mean(math.log(q[r] / min(q.values())) for q in scores.values()))
            for r in grid
        ]
        output[model] = dict(rate=rate, ratios=geo, rates=grid, scores=scores)
    return output


def control(choices):
    return dict(
        id="figconvunet-E03-range",
        model="figconvunet",
        ex="E03",
        rate=choices["figconvunet"]["rate"],
        role="control",
        updates=800,
        batch=1,
        seed=41,
    )
