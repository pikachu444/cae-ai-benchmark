"""Read the original immutable roster, then apply the input parity gate. No submission code."""

from context import V, rd, rows, sha, table
from roster10 import R, WAVES
from protocol7 import select_rate
from local16 import D
import math, statistics

BASE = V / "tools/review16"
POLICY = BASE / "policy16.json"
RULE = rd(POLICY)
EX = RULE["examples"]
NEMO = RULE["models"]
PILOT = "cae-v16-pilot"
SEARCH = "cae-v16-lr"
SCALE = RULE["retry_lr_multipliers"]
ROSTER = rd(R / "roster.json")
RATES = ROSTER["rates"]


def catalog():
    return [s for w in ROSTER["waves"].values() for s in sum(w["slots"], [])]


def pilot_jobs(names, search=False):
    expected = [s for s in catalog() if s["ex"] in EX and s["model"] in names]
    assert len(expected) == 3 * len(names) and set(names) <= set(NEMO)
    # Reuse the original middle point, with identical seed and loaded data.
    return [
        dict(
            s,
            role="pilot",
            updates=800,
            id="r16-" + s["id"] + "-" + str(k),
            rate=s["rate"] * SCALE[k],
        )
        for s in expected
        for k in ([0, 2] if search else [1])
    ]


def read_scores(name):
    dest = R / name
    proof = rd(dest / "verified.json")
    assert proof["scored"] == sha(dest / "scored.csv")
    assert proof["policy"] == sha(POLICY)
    return rows(dest / "scored.csv")


def assess(results, models):
    info = {}
    for m in models:
        scores = {e: {} for e in EX}
        for r in results:
            if r["model"] != m:
                continue
            e = r["ex"]
            ref = rd(D / "baselines" / e / "verified.json")["scores"]["matched_mean"]
            assert (
                math.isclose(float(r["matched_mean"]), ref) and int(r["updates"]) == 800
            )
            rate = float(r["rate"])
            assert rate not in scores[e]
            scores[e][rate] = float(r["case_pct"])
        base = RATES[m]
        grid = [base * f for f in SCALE]
        if all(set(s) == {base} for s in scores.values()):
            chosen = base
        else:
            chosen = select_rate(scores, grid)
        ratios = {
            e: scores[e][chosen]
            / rd(D / "baselines" / e / "verified.json")["scores"]["matched_mean"]
            for e in EX
        }
        assert all(math.isfinite(q) and q > 0 for q in ratios.values())
        info[m] = dict(
            rate=chosen,
            ratio=ratios,
            passed=all(q < 1 for q in ratios.values()),
            search=len(scores[EX[0]]) == 1
            and max(ratios.values()) >= RULE["large_miss_ratio"],
            scores={e: scores[e][chosen] for e in EX},
        )
    return info


def first():
    return assess(read_scores(PILOT), NEMO)


def search_names():
    return [m for m, d in first().items() if d["search"]]


def decision():
    pilots = read_scores(PILOT)
    results = pilots + (read_scores(SEARCH) if search_names() else [])
    return assess(results, NEMO)


def estimates():
    # Original T4 wall times by model and example. Other meshes use a size-class estimate.
    completed = {}
    for wave in ("bend", "front", "plate", "rail"):
        path = R / f"cae-main-{wave}-v10/validation.csv"
        if not path.exists():
            continue
        for r in rows(path):
            completed[r["model"], r["ex"]] = (
                float(r["seconds"]),
                float(r["validation_s"]),
            )
    cost = {}
    for s in catalog():
        m, e = s["model"], s["ex"]
        if (m, e) in completed:
            elapsed, val = completed[m, e]
            scale = 1
        else:
            elapsed, val = [
                statistics.mean(x) for x in zip(*(completed[m, i] for i in EX))
            ]
            scale = 1.5 if len(e) == 2 or e == "E02" else 1
        cost[m, e] = (scale * (elapsed + val), scale * (elapsed / 10 + val / 40))
    return cost


def allocate(jobs, cost):
    def runtime(s):
        return cost[s["model"], s["ex"]][int(s["role"] == "pilot")]

    q = [[], []]
    loads = [0.0, 0.0]
    for s in sorted(jobs, key=runtime, reverse=True):
        i = loads.index(min(loads))
        q[i].append(s)
        loads[i] += runtime(s)
    assert len(jobs) == len({s["id"] for s in jobs}) and jobs
    return q, loads


def mains(wave, family, outcomes=None):
    jobs = []
    for item in sum(ROSTER["waves"][wave]["slots"], []):
        m = item["model"]
        if family == "crash" and m.startswith("lite-"):
            rate = RATES[m]
        elif family == "nemo" and m in NEMO and outcomes[m]["passed"]:
            rate = outcomes[m]["rate"]
        else:
            continue
        jobs.append(dict(item, rate=rate, id="r16-" + item["id"]))
    return jobs


def costs():
    cost = estimates()
    full = {m: dict(passed=True, rate=RATES[m]) for m in NEMO}
    detail = []
    for label, jobs in [
        ("pilot", pilot_jobs(NEMO)),
        ("max-search", pilot_jobs(NEMO, True)),
    ] + [
        (family + "-" + w, mains(w, family, full))
        for family in ["nemo", "crash"]
        for w in WAVES
    ]:
        slots, loads = allocate(jobs, cost)
        detail.append(
            dict(
                label=label,
                count=len(jobs),
                gpu_h=sum(loads) / 3600,
                wall_h=max(loads) / 3600,
            )
        )
    table(D / "budget.csv", detail)
    for title, group in [
        ("pilot", detail[:1]),
        ("optional", detail[1:2]),
        ("nemo", detail[2:13]),
        ("old_crash", detail[13:17]),
        ("pending_crash", detail[17:]),
    ]:
        print(
            title,
            sum(x["count"] for x in group),
            *(round(sum(x[k] for x in group), 3) for k in ["gpu_h", "wall_h"]),
        )


if __name__ == "__main__":
    costs()
