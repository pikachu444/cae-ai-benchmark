"""The frozen 34th-round validation rule. No model code, data access or dispatch."""

from decimal import Decimal
from math import isfinite

MODELS = (
    "geotransolver",
    "meshgraphnet",
    "transolver",
    "figconvunet",
    "lite-5M",
    "lite-29M",
)
EXAMPLES = ("E03", "E10")
RATES = dict(
    zip(MODELS, (0.00005, 0.0008, 0.0001, 0.0064, 0.0003, 0.0006), strict=True)
)
LABEL = {0.25: "quarter", 0.5: "half", 1: "base", 2: "double", 4: "quad"}
INITIAL = tuple((m, e, 41, x) for m in MODELS for e in EXAMPLES for x in (0.5, 2))


def key(m, e, seed, mul):
    assert m in RATES and e in EXAMPLES and seed in (41, 42) and mul != 1
    return f"lr34-{m}-{e}-{LABEL[mul]}-s{seed}"


def pair(x):
    if len(x) != 2 or any(not isfinite(v) or v < 0 for v in x):
        raise ValueError("not two finite validation errors")
    return tuple(Decimal(str(v)) for v in x)


def gain(base, trial):
    a, b = pair(base), pair(trial)
    if sum(a) <= 0:
        raise ValueError("undefined gain")
    return float(100 * (sum(a) - sum(b)) / sum(a))


def choose(scores):
    base = pair(scores[1])
    if any(x not in LABEL for x in scores):
        raise ValueError("outside approved search")
    candidates = []
    for x, s in scores.items():
        value = pair(s)
        if (
            x != 1
            and sum(value) < sum(base)
            and sum(value) * 100 <= 95 * sum(base)
            and all(a <= b for a, b in zip(value, base))
        ):
            candidates.append((sum(value), max(1 / x, x), x))
    return min(candidates)[2] if candidates else 1


def same_direction(base, selected):
    a, b = pair(base), pair(selected)
    return sum(b) < sum(a) and all(x <= y for x, y in zip(b, a))


def schedule(reference, observed):
    """Pure, deterministic replay of every authorized wave. No selection with a partial pair."""

    def two(m, s, x):
        return [
            observed[m, e, s, x] if x != 1 else reference[m, e, s] for e in EXAMPLES
        ]

    plan = list(INITIAL)

    def missing():
        if not set(plan) <= set(observed) and not set(observed) <= set(plan):
            raise ValueError("extra or premature pilot")
        return [k for k in plan if k not in observed]

    if missing():
        return missing(), {}
    results = {}
    for m in MODELS:
        first = choose({x: two(m, 41, x) for x in (1, 0.5, 2)})
        edge = first**2
        results[m] = {"first": first, "edge": edge if edge != 1 else None}
        if edge != 1:
            plan.extend((m, e, 41, edge) for e in EXAMPLES)
    if missing():
        return missing(), results
    for m, item in results.items():
        candidate = choose({x: two(m, 41, x) for x in (1, 0.5, 2, item["edge"] or 1)})
        item["candidate"] = candidate
        if candidate != 1:
            plan.extend((m, e, 42, candidate) for e in EXAMPLES)
    if missing():
        return missing(), results
    if set(plan) != set(observed):
        raise ValueError("unexpected pilot")
    for m, item in results.items():
        x = item["candidate"]
        ok = x != 1 and same_direction(two(m, 42, 1), two(m, 42, x))
        item.update(
            old=RATES[m],
            factor=x if ok else 1,
            rate=RATES[m] * (x if ok else 1),
            reason="confirmed"
            if ok
            else "not_replicated"
            if x != 1
            else "no_eligible_change",
            gain41=gain(two(m, 41, 1), two(m, 41, x)),
            gain42=gain(two(m, 42, 1), two(m, 42, x)) if x != 1 else None,
        )
    return [], results
