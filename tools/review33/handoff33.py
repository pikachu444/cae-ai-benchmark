"""Reconcile signed results and superseded main IDs. This module has no queue writes."""

from collections import Counter
from datetime import datetime, timezone, timedelta
from context import rd, rows, sha, V, now, record, table, dump
from decimal import Decimal
from global29 import P as GEO, D as PILOT, PAIRS
from observe32 import KEY
from method29 import active

OUT = V / "out"
PC = OUT / "review25"
FIRST = OUT / "review32/handoff/confirmed.json"
RESULT = OUT / "review33/verified_transition"
KST = timezone(timedelta(hours=9))
ROOT = PILOT / "continuation"
TRACKS = {"p1_dynamic", "p2_collision"}


def above(results):
    values = list(results)
    return len(values) == len(PAIRS) and all(Decimal(str(g)) >= 5 for g in values)


def promotion(specs, jobs, prior, verdict):
    assert {s["id"] for s in specs.values()} == set(specs)
    assert len({(s["track"], s["ex"], s["model"]) for s in specs.values()}) == len(
        specs
    )
    changed = {}
    for old, entry in prior.items():
        prev = entry["previous"]
        assert prev["stage"] == "verified" and prev["spec"]["track"] in TRACKS
        k = entry["successor"]
        assert k == "z29-" + old and old not in specs and old not in jobs
        assert (
            entry["reason"] == "superseded_design_scaling" and jobs[k]["prior"] == old
        )
        s = specs[k]
        assert verdict[s["model"]] == "adopt" and s == dict(prev["spec"], id=k)
        assert jobs[k]["owner"] == "pc" and jobs[k]["design_scaling"] == "global_z"
        changed[k] = dict(
            model=s["model"],
            ex=s["ex"],
            old=old,
            new=k,
            source=prev["owner"],
            prior_id=prev.get("run_id"),
            stage=jobs[k]["stage"],
        )
    return list(changed.values())


def case_pairs(choices):
    data = rows(GEO / "validation.csv") + rows(PILOT / "validation.csv")
    result = []
    for model, decision in choices.items():
        gains = rd(
            PILOT / ("global.json" if model == "geotransolver" else model + ".json")
        )["gain_percent"]
        assert (decision == "adopt") == above(gains.values())
        for ex, seed in PAIRS:
            p = {
                r["arm"]: r
                for r in data
                if r["model"] == model and r["ex"] == ex and int(r["seed"]) == seed
            }
            a, b = p["control"], p["global_z"]
            assert all(
                a[k] == b[k]
                for k in (
                    "order",
                    "initial",
                    "cases",
                    "zero",
                    "train_mean",
                    "matched_mean",
                    "rate",
                )
            )
            gain = float(gains[f"{ex}-{seed}"])
            assert (
                abs(gain - 100 * (1 - float(b["case_pct"]) / float(a["case_pct"])))
                < 1e-8
            )
            result.append(
                dict(
                    model=model,
                    ex=ex,
                    seed=seed,
                    decision=decision,
                    control=a["case_pct"],
                    global_z=b["case_pct"],
                    gain=gain,
                    zero=a["zero"],
                    train_mean=a["train_mean"],
                    matched_mean=a["matched_mean"],
                )
            )
    return result


def hourly(s, weights, sizes):
    m, e = s["model"], s["ex"]
    field = (
        "nodes" if m in ("transolver", "geotransolver", "figconvunet") else "elements"
    )
    f = max(1.0, sizes[e][field]["mean"] / sizes["E08"][field]["mean"])
    return f * weights[m] * s["updates"] / 3600


def eta(specs, jobs, at, step):
    # Keep the previous 30/31 cost envelope but replace the counted items
    # with the actual signed main roster (including Kaggle-origin reruns).
    weights = rd(PC / "summary.json")["forecast"]["per_update"]
    sizes = rd(OUT / "review22/mesh/sizes.json")
    geo = rows(GEO / "validation.csv")

    def control(seed):
        return sum(
            float(s["wall_s"])
            for s in geo
            if s["arm"] == "control" and int(s["seed"]) == seed
        )

    factor = control(42) / control(41)
    costs = Counter()
    left = Counter()
    for k, s in specs.items():
        j = jobs[k]
        if j["stage"] == "verified" or j["owner"] != "pc":
            continue
        cost = hourly(s, weights, sizes)
        if k == KEY:
            cost *= 1 - step / s["updates"]
        costs[s["track"]] += cost
        left[s["track"]] += 1
    normal = sum(costs.values())

    def finish(hours):
        return (
            datetime.fromisoformat(at).astimezone(KST) + timedelta(hours=hours + 2.5)
        ).isoformat(timespec="minutes")

    return dict(
        at=at,
        raw_hours=costs,
        pending=left,
        fe_hours=2.5,
        slowdown=factor,
        normal_finish=finish(normal),
        limited_finish=finish(factor * normal),
        limited_hours=factor * normal,
        excluded_k2=[
            k
            for k in specs
            if jobs[k]["owner"] == "k2" and jobs[k]["stage"] != "verified"
        ],
    )


def verify_files(assets, manifest, root=ROOT):
    # injection29 is shared with the completed pilots. All other files are
    # staged in the immutable continuation directory.
    assert {"injection29.py", "method29.py", "serial29.py"}.issubset(assets)
    for name, digest in assets.items():
        source = root.parent if name == "injection29.py" else root
        assert sha(source / name) == digest == manifest["files"][name]


def check():
    from selection29 import final_decisions

    first = rd(FIRST)
    q = rd(PC / "owners.json")
    sign = rd(ROOT / "contract.json")
    assert q["scale29"]["contract"] == sha(ROOT / "contract.json")
    for key, filename in [
        ("roster", "roster"),
        ("application", "application"),
        ("previous", "previous"),
    ]:
        assert sha(ROOT / (filename + ".json")) == sign[key]
    choices = final_decisions()
    specs = rd(ROOT / "roster.json")
    assert len(specs) == 102 and q["scale29"]["decisions"] == choices
    jobs = q["jobs"]
    spec = specs[KEY]
    job = jobs[KEY]
    start = rd(PC / KEY / "started.json")
    assert all(
        start[k] == first[k] == job[k] for k in ("run_id", "session", "manifest")
    )
    assert job["owner"] == "pc" and job["design_scaling"] == "global_z"
    assert sha(PC / KEY / "manifest.json") == first["manifest"]
    assert first["step"] > 0 and first["key"] == KEY
    manifest = rd(PC / KEY / "manifest.json")
    verify_files(sign["assets"], manifest)
    assert manifest["pc_owner"] == KEY and manifest["session"] == first["session"]
    assert manifest["commit"] == first["commit"] == start["commit"]
    assert start["spec"] == spec and start["machine"] == "RTX3060"
    profile = active(spec, manifest["selection29"], manifest["examples"]["E08"])
    assert profile == rd(PILOT / "calibration/E08.json")
    assert len(set(profile["train_ids"])) == profile["n"]
    assert profile and spec["ex"] == "E08" and spec["rate"] == 5.0e-5
    for k, s in specs.items():
        assert jobs[k]["spec"] == s and s["role"] == "main"
        expect = s["track"] in TRACKS and choices[s["model"]] == "adopt"
        assert (k in q["scale29"]["scaled"]) == expect
        assert (jobs[k].get("design_scaling") == "global_z") == expect
    extra = promotion(specs, jobs, q["prior29"], choices)
    before = rd(ROOT / "previous.json")["jobs"]
    assert {r["old"] for r in extra} == {
        k
        for k, j in before.items()
        if j["stage"] == "verified"
        and j["spec"]["track"] in TRACKS
        and choices[j["spec"]["model"]] == "adopt"
    }
    return (
        case_pairs(choices),
        extra,
        dict(
            first=first,
            method=choices,
            profile_count=profile["n"],
            scaled=len(q["scale29"]["scaled"]),
            states=Counter(jobs[k]["stage"] for k in specs),
            estimate=eta(specs, jobs, first["at"], first["step"]),
        ),
    )


if __name__ == "__main__":
    assert __debug__
    summary, changes, info = check()
    if not (RESULT / "finished.json").exists():
        record(
            RESULT,
            dict(
                pilots=sha(PILOT / "complete.json"),
                handoff=sha(FIRST),
                contract=sha(ROOT / "contract.json"),
            ),
        )
        table(RESULT / "decisions.csv", summary)
        table(RESULT / "superseded.csv", changes)
        dump(
            RESULT / "finished.json",
            dict(
                at=now(),
                decisions=sha(RESULT / "decisions.csv"),
                reruns=sha(RESULT / "superseded.csv"),
                **info,
            ),
        )
    else:
        prior = rd(RESULT / "finished.json")
        assert prior["method"] == info["method"] and prior["first"] == info["first"]
        assert prior["decisions"] == sha(RESULT / "decisions.csv") and prior[
            "reruns"
        ] == sha(RESULT / "superseded.csv")
        assert {r["new"] for r in rows(RESULT / "superseded.csv")} == {
            r["new"] for r in changes
        }
    print(len(summary), len(changes))
