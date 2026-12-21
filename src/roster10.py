"""Freeze the complete 102-run allocation. A wave is a single two-device Kaggle session."""

from context import V, rd, sha, rows, dump, table
from budget7 import slots
import statistics
from grid10 import assign
from protocol7 import json_sha

R = V / "out/review10"
P = V / "conf/decision_v10.json"
LR = R / "cae-p1-expand-v10/verified.json"
PREV = V / "out/review9/cae-p1-search-rest-v9/validation.csv"
WAVES = {
    "bend": ("p1_dynamic", ("E03", "E07"), "pilots"),
    "front": ("p1_dynamic", ("E10",), "pilots"),
    "plate": ("p1_dynamic", ("E01", "E04"), "dynamic"),
    "rail": ("p1_dynamic", ("E05", "E06"), "dynamic"),
    "impact": ("p1_dynamic", ("E08", "E09"), "dynamic"),
    "tube": ("p1_dynamic", ("E02",), "dynamic"),
    "thermal": ("p1_static", ("E8",), "thermal"),
    "housing": ("p1_static", ("E9",), "housing"),
    "side": ("p2_collision", ("01",), "side"),
    "beam": ("p2_collision", ("02",), "beam"),
    "phone": ("p2_phone", ("09",), "phone"),
}


def slug(wave):
    return "cae-main-" + wave + "-v10"


def schedule(policy, rates):
    jobs = [t for t in slots(policy) if t["stage"] == "main"]
    assert len(jobs) == 102 and set(rates) == set(policy["audit_complete"])
    by_wave = {}
    history = rows(PREV)
    cost = {}
    for m in rates:
        time = {}
        for ex in policy["lr"]["examples"]:
            valid = [
                r
                for r in history
                if r["ex"] == ex
                and r["model"] == m
                and r["role"] == "lr"
                and r["seconds"]
            ]
            time[ex] = statistics.mean(
                float(r["seconds"]) / 800 + float(r["validation_s"]) / 200
                for r in valid
            )
        proxy = statistics.mean(time.values())
        for ex in (
            "E01",
            "E02",
            "E04",
            "E05",
            "E06",
            "E08",
            "E09",
            "E8",
            "E9",
            "01",
            "02",
            "09",
        ):
            time[ex] = proxy * (1.5 if len(ex) == 2 or ex == "E02" else 1.0)
        cost[m] = time
    for wave, (track, cases, group) in WAVES.items():
        specs = []
        for j in jobs:
            ex, model = j["example"], j["model"]
            if track != j["track"] or ex not in cases:
                continue
            specs.append(
                dict(
                    track=track,
                    ex=ex,
                    model=model,
                    id=f"{track}-{model}-{ex}-s41",
                    role="main",
                    updates=8000,
                    batch=1,
                    seed=41,
                    rate=rates[model],
                )
            )
        queues = assign(specs, cost)
        estimate = [sum(cost[j["model"]][j["ex"]] * 8000 for j in q) for q in queues]
        by_wave[wave] = dict(slots=queues, group=group, expected_s=estimate)
    ids = [s["id"] for x in by_wave.values() for q in x["slots"] for s in q]
    assert len(ids) == len(set(ids)) == 102
    return by_wave


def freeze():
    policy = rd(P)
    receipt = rd(LR)
    assert receipt["policy_sha"] == sha(P) and receipt["baseline_sha"] == sha(PREV)
    assert receipt["extension_sha"] == sha(LR.parent / "validation.csv")
    assert receipt["source"] == sha(LR.parent / "received/selection.json")
    rates = {n: d["rate"] for n, d in receipt["selected"].items()}
    waves = schedule(policy, rates)
    result = dict(
        lr_sha=sha(LR), policy_sha=sha(P), rates=rates, waves=waves, updates=816000
    )
    out = R / "roster.json"
    if out.exists():
        assert rd(out) == result
    else:
        table(
            R / "roster.csv",
            [
                dict(wave=w, slot=i, **s)
                for w, x in waves.items()
                for i, q in enumerate(x["slots"])
                for s in q
            ],
        )
        dump(out, result)
    return result
