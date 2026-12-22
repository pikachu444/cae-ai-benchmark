"""Cross-check the LR evidence, including the one-times controls. No model or queue writes."""

import sys
from statistics import mean

from forecast34 import snapshot
from freeze34 import APP, PLAN, RESULT, ROOT, SIGN, digest, validated
from guard34 import AR, GATE, GEO, PC, C, D, V
from policy34 import EXAMPLES, MODELS, RATES, gain
from prep34 import original
from sweep34 import replay

from context import dump, now, rd, record, rows, sha, table


def compare(records):
    indexed = {}
    runs = set()
    baselines = {}
    for r in records:
        model, ex, seed = r["model"], r["ex"], int(r["seed"])
        factor = float(r.get("multiplier", 1))
        assert ex in EXAMPLES and seed in (41, 42)
        assert float(r["rate"]) == factor * RATES[model]
        assert int(r["updates"]) == 800 and r["arm"] == "global_z"
        key = (model, seed, factor)
        pair = indexed.setdefault(key, {})
        assert ex not in pair and r["run_id"] not in runs
        runs.add(r["run_id"])
        pair[ex] = float(r["case_pct"])
        b = tuple(float(r[k]) for k in ("zero", "train_mean", "matched_mean"))
        assert b[0] == 100 and baselines.setdefault(ex, b) == b
    result = []
    for (m, s, x), v in indexed.items():
        assert set(v) == set(EXAMPLES)
        a, b = [v[e] for e in EXAMPLES]
        control = [indexed[m, s, 1][e] for e in EXAMPLES]
        result.append(
            {
                "model": m,
                "seed": s,
                "multiplier": x,
                "lr": x * RATES[m],
                "E03": a,
                "E10": b,
                "avg": mean([a, b]),
                "reduction": gain(control, [a, b]),
                "no_worse": a <= control[0] and b <= control[1],
            }
        )
    result.sort(key=lambda v: (MODELS.index(v["model"]), v["seed"], v["multiplier"]))
    return result, baselines


def masks(work):
    from power30 import classify, intervals, validate
    from telemetry25 import stream

    last = rd(GATE / "last_events.json")
    path = GATE / "power_events" / last["path"]
    assert last["sha"] == sha(path)
    periods = intervals(rd(path))
    frames = list(stream(PC / "device.jsonl"))
    result = []
    for w in work:
        j, r, a = [rd(w / n) for n in ["run.json", "result.json", "verified.json"]]
        assert r["run_id"] == j["run_id"] and sha(w / "result.json") == a["result"]
        assert r["session"] == a["session"] == j["session"]
        assert sha(w / "run.json") == a["config"] == r["config_sha256"]
        assert validate(r, a["scored"], j["spec"]["updates"])
        start, end = j["started"], r["ended"]
        mask = classify(
            start, end, periods, frames, j.get("solo", True), end <= last["at"]
        )
        result.append(
            dict(
                id=w.name,
                n=r["updates"],
                run_id=j["run_id"],
                verified=sha(w / "verified.json"),
                **mask,
            )
        )
    return sorted(result, key=lambda v: v["id"])


def inspect_previous(before, after, signed):
    # The 19th-round pilot reservations also live in owners.json.
    # Only the signed main roster participates in the LR change.
    assert {k for k, v in before.items() if v["spec"]["role"] == "main"} == set(signed)
    for k, v in before.items():
        if k in signed:
            assert signed[k] == v["spec"]
        else:
            assert v["spec"]["role"] == "pilot" and after[k] == v
    return {k: before[k] for k in signed}


def proof():
    choices = validated()
    pilots, remaining, replayed = replay()
    assert not remaining and choices == replayed
    control = rows(D / "reference.csv")
    comparisons, baseline = compare(control + list(pilots.values()))
    assert len(comparisons) * 2 == 24 + len(pilots)
    cfg = rd(SIGN)
    for k, p in {
        "application": APP,
        "roster": PLAN,
        "selection": RESULT,
        "changes": ROOT / "changes.json",
    }.items():
        assert sha(p) == cfg[k]
    q = rd(PC / "owners.json")
    specs = rd(PLAN)
    assert q["lr34"]["contract"] == sha(SIGN)
    changed = rd(ROOT / "changes.json")
    assert cfg["previous"] == sha(ROOT / "previous.json")
    assert cfg["source"] == sha(C / "contract.json")
    assert rd(C / "contract.json")["roster"] == sha(C / "roster.json")
    old = inspect_previous(
        rd(ROOT / "previous.json")["jobs"], q["jobs"], rd(C / "roster.json")
    )
    assert len(specs) == len(old) == 102
    for k, s in specs.items():
        assert q["jobs"][k]["spec"] == s
        if k in changed:
            a = changed[k]
            src = old[a["old"]]["spec"]
            assert digest(src) == a["before"] and digest(s) == a["after"]
            assert s == dict(src, id=k, rate=choices[s["model"]]["rate"])
            assert s["rate"] != src["rate"]
        else:
            assert old[k]["spec"] == s
    assert set(q["prior34"]) == (
        {GEO} if choices["geotransolver"]["factor"] != 1 else set()
    )
    assert len(changed) == 12 * sum(v["factor"] != 1 for v in choices.values())
    evidence = [original(r["model"], r["ex"], int(r["seed"]))[2] for r in control]
    evidence.extend(D / "gpu" / r["id"] for r in pilots.values())
    evidence.extend(V / "out/review21" / k for k in (GEO, AR))
    timing = masks(evidence)
    return comparisons, baseline, timing


def capture():
    summary, base, timing = proof()
    estimate = snapshot()
    out = D / "verification"
    record(out, {"frozen": sha(SIGN), "primary": sha(RESULT), "split": "validation"})
    table(out / "rates.csv", summary)
    table(out / "power.csv", timing)
    dump(out / "forecast.json", estimate)
    dump(
        out / "verified.json",
        {
            "at": now(),
            "baselines": base,
            "rates": sha(out / "rates.csv"),
            "power": sha(out / "power.csv"),
            "forecast": sha(out / "forecast.json"),
        },
    )


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--capture"]:
        capture()
    elif sys.argv[1:] == ["--check-only"]:
        comparisons, base, timing = proof()
        print(len(comparisons), base, len(timing))
    else:
        raise ValueError("mode")
