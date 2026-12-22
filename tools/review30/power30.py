"""Append-only provenance of event reads, and a conservative time mask separate from immutable scores."""

import sys, time, base64, math, subprocess, json, fcntl
from datetime import datetime
from statistics import median
from context import V, rd, sha, rows, table, dump, commit, now
from lane25 import SSH, OUT, O
from telemetry25 import stream
from progress29 import verified_rows
from global29 import D, P
from report25 import stamp
from prep29 import MODELS

ROOT = V / "out/review30"
WINDOW = "2026-12-22T07:42:28.830901+00:00"
CUT = datetime.fromisoformat(WINDOW).timestamp()


def fetch():
    # Read the two event IDs only. No power or session settings are ever written.
    script = """$ProgressPreference='SilentlyContinue'
$ErrorActionPreference='Stop'
Get-WinEvent -FilterHashtable @{ LogName='System'; ProviderName='Microsoft-Windows-Kernel-Power'; Id=506,507; StartTime=[datetime]'2026-12-22T13:00:00' } | Select-Object Id,RecordId,@{Name='at';Expression={$_.TimeCreated.ToUniversalTime().ToString('o')}} | ConvertTo-Json -Compress"""
    encoded = base64.b64encode(script.encode("utf-16le")).decode()
    events = json.loads(
        subprocess.check_output(
            SSH
            + ["powershell.exe -NonInteractive -NoProfile -EncodedCommand " + encoded],
            stderr=subprocess.DEVNULL,
            timeout=35,
        )
    )
    assert all(x in events for x in rd(ROOT / "events.json"))
    path = ROOT / "power_events" / ("%d.json" % events[0]["RecordId"])
    if not path.exists():
        dump(path, events)
    assert rd(path) == events
    dump(ROOT / "last_events.json", dict(at=time.time(), path=path.name, sha=sha(path)))


def intervals(events):
    found = []
    for row in sorted(events, key=lambda x: x["RecordId"]):
        at = datetime.fromisoformat(row["at"]).timestamp()
        if row["Id"] == 506:
            if not found or math.isfinite(found[-1][1]):
                found.append([at, math.inf])
        elif row["Id"] == 507 and found and math.isinf(found[-1][1]):
            assert at > found[-1][0]
            found[-1][1] = at
    return found


def classify(start, end, periods, frames, solo=True, fresh=True):
    assert start < end
    samples = [x for x in frames if start <= x["t"] < end]
    duration = sum(max(0, min(end, b) - max(start, a)) for a, b in periods)
    gaps = [start] + [x["t"] for x in samples] + [end]
    full = max(y - x for x, y in zip(gaps, gaps[1:])) <= 25

    def med(k):
        items = [
            float(x[k]) for x in samples if str(x.get(k)).replace(".", "").isdigit()
        ]
        return round(median(items), 2) if items else None

    watts = med("power.draw")
    sm = med("clocks.sm")
    limited = bool(sm and watts and sm < 1050 and watts <= 56)
    tag = (
        ("mixed" if duration < end - start else "standby")
        if duration > 0
        else ("low" if limited else "outside")
    )
    ok = (
        solo
        and full
        and fresh
        and tag == "outside"
        and watts is not None
        and sm is not None
    )
    return dict(
        period=tag,
        overlap_s=round(duration, 2),
        samples=len(samples),
        watts=watts,
        sm_mhz=sm,
        full=full,
        solo=solo,
        events_through_end=fresh,
        time_comparable=ok,
    )


def validate(r, s, n):
    assert (
        n in (800, 8000)
        and r["stopped"] == "fixed_N"
        and r["updates"] == r["samples"] == n
    )
    assert [p["step"] for p in r["trace"]] == list(range(200, n + 1, 200))
    assert all(
        math.isfinite(v[k])
        for v in r["trace"]
        for k in ("objective", "relative_pct", "rmse_mm")
    )
    assert math.isclose(float(s["case_pct"]), r["relative_pct"], abs_tol=1e-7)
    assert math.isclose(float(s["case_mm"]), r["rmse_mm"], abs_tol=1e-7)
    return True


def records():
    last = rd(ROOT / "last_events.json")
    events = ROOT / "power_events" / last["path"]
    assert last["sha"] == sha(events)
    periods = intervals(rd(events))
    assert any(abs(a - CUT) < 0.01 for a, _ in periods)
    frames = list(stream(OUT / "device.jsonl"))
    jobs = rd(OUT / "owners.json")["jobs"]
    result = []
    for home in (O, P / "gpu", D / "gpu"):
        for p in home.glob("*/verified.json"):
            a = rd(p)
            w = p.parent
            if not (w / "result.json").exists():
                continue
            r = rd(w / "result.json")
            if "3060" not in r.get("device", ""):
                continue
            j = rd(w / "run.json")
            assert a["result"] == sha(w / "result.json") and a["config"] == r[
                "config_sha256"
            ] == sha(w / "run.json")
            assert (
                r["run_id"] == j["run_id"]
                and a["session"] == r["session"] == j["session"]
            )
            assert validate(r, a["scored"], j["spec"]["updates"])
            b, e = j["started"], r["ended"]
            solo = j.get("solo", True) and not jobs.get(w.name, {}).get(
                "overlap", False
            )
            mask = classify(b, e, periods, frames, solo, e <= last["at"])
            result.append(
                dict(
                    id=w.name,
                    start=stamp(b),
                    end=stamp(e),
                    run_id=r["run_id"],
                    n=r["updates"],
                    signed=sha(p),
                    score_reproduced=True,
                    **mask,
                )
            )
    for parent in (V / "out/review20", OUT):
        for file in parent.glob("*/result.json"):
            item = rd(file)
            if item.get("step", item.get("updates")) != 200 or "3060" not in item.get(
                "device", ""
            ):
                continue
            b = item["started"]
            e = item.get("ended") or rd(file.parent / "state.json")["at"]
            mask = classify(b, e, periods, frames, fresh=e <= last["at"])
            mask["time_comparable"] = False
            result.append(
                dict(
                    id=parent.name + "-" + file.parent.name,
                    start=stamp(b),
                    end=stamp(e),
                    run_id=item["run_id"],
                    n=200,
                    signed=sha(file),
                    score_reproduced=None,
                    **mask,
                )
            )
    return sorted(result, key=lambda x: x["start"])


def estimate(snapshot, live, clock):
    # A pair of envelopes, not a causal estimate of power or a confidence interval.
    geo = verified_rows(P)
    costs = {(a["ex"], a["seed"]): a["wall_s"] for a in geo if a["arm"] == "control"}
    normal = {e: costs[e, 41] for e in ("E03", "E10")}
    low = {e: costs[e, 42] for e in normal}
    ratio = {e: low[e] / normal[e] for e in normal}
    scale = sum(low.values()) / sum(normal.values())
    weights = rd(OUT / "summary.json")["forecast"]["per_update"]
    signed = {(x["model"], x["ex"], x["seed"], x["arm"]) for x in snapshot}
    overhead = rd(D / "pc-forecast.json")["estimate"]["overhead_s"]
    current = live["job"]["spec"]
    state = live.get("state", {})
    # Use complete E03/E10 pairs at reduced power, or a current estimate after a validation.
    draw = {}
    for m in MODELS:
        for e in normal:
            walls = [x["wall_s"] for x in snapshot if x["model"] == m and x["ex"] == e]
            if walls:
                draw[m, e] = median(walls)
    active = (current["model"], current["ex"])
    step = state.get("step", 0)
    if step >= 200 and active not in draw:
        draw[active] = (
            state["elapsed"] * 800 / step
            + state["validation_s"] * 4 / (step // 200)
            + 12
        )
    possible = {"geotransolver"}
    fixed = {"geotransolver"}
    for m in MODELS:
        pairs = {
            (a["ex"], a["seed"], a["arm"]): a["case_pct"]
            for a in snapshot
            if a["model"] == m
        }
        if any(
            v > 0.95 * pairs[e, s, "control"]
            for (e, s, a), v in pairs.items()
            if a == "global_z"
        ):
            continue
        possible.add(m)
        if len(pairs) == 8:
            fixed.add(m)
    sizes = rd(V / "out/review22/mesh/sizes.json")

    def cost(s):
        m, e = s["model"], s["ex"]
        field = (
            "nodes"
            if m in ("transolver", "geotransolver", "figconvunet")
            else "elements"
        )
        return (
            weights[m]
            * 8000
            * max(1, sizes[e][field]["mean"] / sizes["E08"][field]["mean"])
        )

    tasks = [
        a["spec"]
        for a in rd(OUT / "owners.json")["jobs"].values()
        if a["owner"] == "pc"
        and a["spec"]["role"] == "main"
        and a["stage"] in ("reserved", "wait_global29")
    ]
    previous = rows(OUT / "validation.csv")
    pending = sum(map(cost, tasks))
    extras = [
        sum(cost(x) for x in previous if x["model"] in group)
        for group in (fixed, possible)
    ]
    data = dict(
        at=stamp(clock),
        n=len(snapshot),
        remaining_mains=len(tasks),
        ratios=ratio,
        slowdown=scale,
        pre_power_h=pending / 3600,
        extras_h=[s / 3600 for s in extras],
        fe_h=2.5,
    )
    for mode, factor in [("normal", 1), ("limited", scale)]:
        left = 0
        for m in MODELS:
            for e in normal:
                for s in (41, 42):
                    for arm in ("control", "global_z"):
                        if (m, e, s, arm) in signed:
                            continue
                        d = draw.get(
                            (m, e), low[e] * weights[m] / weights["geotransolver"]
                        )
                        if (
                            (m, e) == active
                            and s == current["seed"]
                            and arm
                            == live["job"]["spec"].get(
                                "arm", live["key"].split("-")[-2]
                            )
                        ):
                            d *= max(0, 1 - step / 800)
                        left += d / (ratio[e] if mode == "normal" else 1) + overhead
        data[mode] = dict(
            pilot=stamp(clock + left),
            remaining_h=left / 3600,
            end=[stamp(clock + left + (pending + x) * factor + 9000) for x in extras],
        )
    return data


def snapshot():
    rec = records()
    table(ROOT / "power.csv", rec)
    data = dict(
        at=now(),
        code=commit(),
        source=sha(__file__),
        audit=sha(ROOT / "power.csv"),
        event=rd(ROOT / "last_events.json"),
        count=len(rec),
        overlap=sum(x["overlap_s"] > 0 for x in rec),
    )
    if not (D / "complete.json").exists():
        data["eta"] = estimate(verified_rows(D), rd(D / "live.json"), time.time())
    dump(ROOT / "power.json", data)
    return data


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--watch"], ["--check"])
    if sys.argv[1:] == ["--check"]:
        fetch()
        print(snapshot())
    else:
        with (ROOT / "power.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while not (ROOT / "STOP").exists():
                try:
                    if time.time() - rd(ROOT / "last_events.json")["at"] > 900:
                        fetch()
                    snapshot()
                except (OSError, ValueError, subprocess.SubprocessError) as e:
                    print(now(), type(e).__name__, flush=True)
                if (D / "continuation/events.jsonl").exists() and any(
                    x["stage"] == "drained"
                    for x in stream(D / "continuation/events.jsonl")
                ):
                    break
                time.sleep(90)
