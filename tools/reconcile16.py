"""Independent consistency check of the 16b tables plus a quota-aware, non-submitting forecast."""

import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean, median

from context import V, rd, rows, sha

sys.path[:0] = [str(V / "tools/decision16"), str(V / "tools/review16")]
from compare import AR, POLICY, B, historical
from gate16 import EX, NEMO, PILOT, RATES, R, allocate, catalog, estimates


def csv_checks(waves):
    controls = historical()
    scores = defaultdict(dict)
    costs = {}
    clock = defaultdict(list)
    for wave in waves:
        folder = R / wave
        proof = rd(folder / "verified.json")
        assert proof["original"] == sha(folder / "validation.csv")
        assert proof["scored"] == sha(folder / "scored.csv")
        validation = rows(folder / "validation.csv")
        rescored = rows(folder / "scored.csv")
        elapsed = 0
        for trial, res in zip(validation, rescored, strict=True):
            m, ex, lr = trial["model"], trial["ex"], float(trial["rate"])
            assert m in NEMO and ex in EX and trial["id"] == res["id"]
            assert trial["updates"] == res["updates"] == trial["samples"] == "800"
            assert trial["seed"] == "41" and trial["batch"] == "1"
            assert trial["config_sha256"] == res["config"]
            assert trial["fields_sha256"] == res["fields"]
            assert ex not in scores[m, lr]
            detail = folder / "received" / (res["id"] + ".fields.scored.csv")
            assert sha(detail) == res["detail"]
            cases = rows(detail)
            names = {r["model"] for r in cases}
            assert names == {m, "zero", "train_mean", "matched_mean"}
            for which in names:
                group = [float(r["relative_pct"]) for r in cases if r["model"] == which]
                assert len(group) == {"E03": 15, "E07": 12, "E10": 7}[ex]
                assert math.isclose(
                    mean(group),
                    float(res["case_pct" if which == m else which]),
                    rel_tol=1e-10,
                )
            assert math.isclose(
                float(res["case_pct"]), float(trial["relative_pct"]), rel_tol=1e-8
            )
            scores[m, lr][ex] = res
            train, val = float(trial["seconds"]), float(trial["validation_s"])
            clock[m, ex].append(10 * train + 40 * val)
            elapsed += train + val
        assert len(validation) == proof["count"]
        before, after = rd(folder / "before.json"), rd(folder / "after.json")
        assert before["reset"] == after["reset"]
        costs[wave] = (
            len(validation),
            elapsed / 3600,
            (after["used_s"] - before["used_s"]) / 3600,
        )
    return controls, scores, costs, clock


def check(final):
    config = rd(B / "released.json") if final else None
    pending = set()
    if final and (B / "paired.json").exists():
        full = rd(B / "paired.json")
        assert full["released_sha"] == sha(B / "released.json")
        assert (full["jobs"], full["basis"]) == (config["jobs"], config["basis"])
        config = full
    elif final:
        pending = set(config["deferred"])
        assert pending <= {"geotransolver"}
    waves = [PILOT] if not final else list(config["basis"])
    controls, scores, costs, clock = csv_checks(waves)
    if final:
        assert config["policy"] == sha(POLICY)
        for w in waves:
            assert config["basis"][w] == sha(R / w / "verified.json")
    print("800-update work: count, T4 h, session quota h", costs)
    print(
        "validation compute GPU-h",
        sum(t[1] for t in costs.values()),
        "session quota h",
        sum(t[2] for t in costs.values()),
    )
    for m in NEMO:
        rates = {
            lr: mean(float(cells[e]["case_pct"]) for e in EX)
            for (model, lr), cells in scores.items()
            if model == m
        }
        base = RATES[m]
        allowed = {base}
        if final:
            allowed.update((base / 2, base * 2))
            first = min(allowed, key=lambda lr: (rates[lr], lr))
            if first != base:
                allowed.add(first * 2 if first > base else first / 2)
        assert set(rates) == allowed
        lr = min(rates, key=lambda rate: (rates[rate], rate))
        pair = []
        b = True
        vals = []
        for ex in EX:
            r = scores[m, lr][ex]
            val = float(r["case_pct"])
            vals.append(round(val, 4))
            if ex in ("E07", "E10"):
                b &= val < float(r["matched_mean"])
            old = controls.get((m, lr, ex))
            if not old or m in pending:
                continue
            f = B / "native" / (r["id"] + ".json")
            native = rd(f)
            assert native["historical"] == old and native["fields"] == r["fields"]
            assert native["details"] == sha(f.with_suffix(".csv"))
            historical_cases = rd(V / old["source"])["validation"]
            results = rows(f.with_suffix(".csv"))
            for x, y in zip(historical_cases, results, strict=True):
                assert (x["id"], x["frames"]) == (y["id"], int(y["frames"]))
                assert float(y["device_pct"]) < 0.25
            value = mean(float(v["relative_pct"]) for v in results)
            if m == AR:
                assert math.isclose(val, value, rel_tol=1e-10)
            pair.append((old["score"], value))
        a = None
        averages = [None, None]
        if len(pair) == 3:
            averages = list(map(mean, zip(*pair)))
            a = averages[0] > averages[1]
        if final:
            chosen = config["selection"][m]
            assert chosen["rate"] == lr and chosen["a"] is a and chosen["b"] == b
            assert chosen["passed"] == (a is True and b)
            if m in pending:
                assert not b and not chosen["passed"] and chosen["new_avg"] is None
                averages = [mean(controls[m, lr, e]["score"] for e in EX), "pending"]
            else:
                assert averages == [chosen["old_avg"], chosen["new_avg"]]
        print(m, lr, "same cadence", averages, "common", vals, "A", a, "B", b)
    if final:
        jobs = [s for row in config["jobs"] for s in row["jobs"]]
        required = {
            ("r16-" + s["id"], s["model"], s["ex"])
            for s in catalog()
            if s["model"].startswith("lite")
            or config["selection"][s["model"]]["passed"]
        }
        assert required == {(j["id"], j["model"], j["ex"]) for j in jobs}
        assert len(jobs) == config["count"] == len(required)
        assert all(
            j["updates"] == 8000
            and j["rate"]
            == config["selection"].get(j["model"], {}).get("rate", RATES[j["model"]])
            for j in jobs
        )
        print("main", Counter(j["model"] for j in jobs))
        return config, clock, rd(R / waves[-1] / "after.json")


def forecast(config, clock, quota, scale=1.0):
    # Keep the exact queue allocation and reserved upper bound. Adjust expected time
    # per model by median(800-step train x10 + validation x40) / old wall time.
    cost = estimates()
    factor = {m: median(median(clock[m, e]) / cost[m, e][0] for e in EX) for m in NEMO}
    remaining = quota["allowed_s"] - quota["used_s"]
    next_reset = datetime.fromisoformat(quota["reset"]).replace(tzinfo=timezone.utc)
    start = datetime.fromisoformat(config["at"])
    local = timezone(timedelta(hours=9))
    clock_time = start
    gpu = Counter()
    total = Counter()
    for wave in config["jobs"]:
        slots, baseline = allocate(wave["jobs"], cost)
        name = wave["wave"].split("-")[-1]
        risk = (
            2.6
            if name in ("side", "beam", "phone", "thermal", "housing", "tube")
            else 1.85
        )
        bound = min(42000, max(3600, math.ceil(max(baseline) * risk + 1450)))
        while remaining < bound + 90 or clock_time >= next_reset:
            clock_time = max(next_reset, clock_time)
            next_reset += timedelta(days=7)
            remaining = quota["allowed_s"]
            if scale == 1:
                print("wait until", clock_time.astimezone(local), wave["wave"])
        elapsed = []
        for group in slots:
            s = 0
            for j in group:
                m = j["model"]
                seconds = cost[m, j["ex"]][0] * factor.get(m, 1) * scale
                gpu[m] += seconds / 3600
                total[m] += 1
                s += seconds
            elapsed.append(s)
        session = max(elapsed) + 180
        remaining -= session
        clock_time += timedelta(seconds=session + 120)
    if scale == 1:
        print(
            "by model, jobs, GPU-h",
            [(m, total[m], round(gpu[m], 3)) for m in sorted(gpu)],
        )
    print(
        "scale",
        scale,
        "T4 h",
        round(sum(gpu.values()), 3),
        "finish KST",
        clock_time.astimezone(local).isoformat(timespec="minutes"),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--initial"], ["--check-only"])
    if sys.argv[1] == "--initial":
        check(False)
    else:
        data = check(True)
        for scale in (0.8, 1, 1.2):
            forecast(*data, scale=scale)
