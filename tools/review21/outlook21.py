"""Reproducible capacity scenarios at the first Windows start. No job reservation."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import median
from context import now, rd, rows, sha, dump
from owners21 import O, L, R, PLAN, ALL, remaining, next_pc
from gate16 import EX, NEMO, estimates, allocate
from reconcile16 import csv_checks
from queue21 import need
from extend21 import K
from schedule19 import B
from verify20 import all_results

KST = timezone(timedelta(hours=9))


def stamp(t):
    return datetime.fromtimestamp(t, KST).isoformat(timespec="minutes")


def base():
    cost = estimates()
    basis = rd(B / "released.json")["basis"]
    _, *_, clock = csv_checks(basis)
    factor = {m: median(median(clock[m, e]) / cost[m, e][0] for e in EX) for m in NEMO}
    pilots = defaultdict(list)
    for wave in basis:
        for row in rows(R / wave / "validation.csv"):
            pilots[row["model"], row["ex"]].append(
                float(row["seconds"]) + float(row["validation_s"])
            )

    def duration(s):
        m, e = s["model"], s["ex"]
        return (
            median(pilots[m, e])
            if s["role"] == "pilot"
            else cost[m, e][0] * factor.get(m, 1.0)
        )

    return cost, duration


def simulate(snapshot, continuous, scale=1.0, wait_per_session=0):
    cost, duration = base()
    measured = {r["model"]: r["rate"] for r in all_results()}
    pc = snapshot["pc"]
    first = pc["job"]["spec"]
    live = pc["state"]
    assert first["ex"] == "E01" and live["step"] > 0
    quota = snapshot["kg"]["quota"]
    assert snapshot["kg"]["kernel"] == "queued" and not quota["reserved_s"]
    charged = quota["allowed_s"] - quota["used_s"]
    reset = (
        datetime.fromisoformat(quota["reset"]).replace(tzinfo=timezone.utc).timestamp()
    )
    start = datetime.fromisoformat(snapshot["at"]).timestamp()
    tick = start
    workrate = (live["elapsed"] + live["validation_s"]) / live["step"]
    end = start + (8000 - live["step"]) * workrate * scale + 90
    pc_next = end
    finished = {first["id"]: end}
    reserved = {first["id"]: "pc"}
    current = rd(K / "run.json")["config"]["plan"]
    assert snapshot["claim"] == first["id"]

    def advance(t):
        nonlocal pc_next
        while continuous and pc_next <= t:
            claims = {
                k: dict(owner=v, verified=finished[k] <= pc_next)
                for k, v in reserved.items()
            }
            job = next_pc(dict(claims=claims))
            if not job:
                pending = [
                    finished[k]
                    for k in reserved
                    if ALL[k]["model"] == "transolver" and finished[k] > pc_next
                ]
                if not pending:
                    break
                pc_next = min(pending)
                continue
            m, e = job["model"], job["ex"]
            reserved[job["id"]] = "pc"
            # 200-step E08 measurement, scaled by the T4 cost ratio. Allow 90 s for setup and return.
            pc_next += (
                8000 / measured[m] * cost[m, e][0] / cost[m, "E08"][0] * scale + 90
            )
            finished[job["id"]] = pc_next

    sessions = []
    for name in [K.name, *rd(PLAN)]:
        if name == K.name:
            jobs = sum(current["slots"], [])
        else:
            advance(tick)
            jobs = remaining(name, dict(claims=reserved))
            if tick >= reset or charged < need(name, jobs) + 90:
                tick = max(reset, tick)
                reset += 7 * 86400
                charged = quota["allowed_s"]
                advance(tick)
                jobs = remaining(name, dict(claims=reserved))
        lanes, _ = allocate(jobs, cost)
        load = [sum(duration(job) for job in lane) * scale for lane in lanes]
        charge = max(load) + 180
        tick += wait_per_session + charge + 120
        charged -= charge
        if name != K.name:
            for j in jobs:
                assert j["id"] not in reserved
                reserved[j["id"]] = "kg"
                finished[j["id"]] = tick
        sessions.append(
            dict(
                name=name,
                count=len(jobs),
                gpu=sum(load) / 3600,
                quota=charge / 3600,
                eta=stamp(tick),
            )
        )
    assert (
        set(reserved) == set(ALL)
        and sum(r["count"] for r in sessions)
        + sum(x == "pc" for x in reserved.values())
        == 104
    )
    return dict(
        continuous=continuous,
        scale=scale,
        queue_hours=wait_per_session / 3600,
        pc=sum(x == "pc" for x in reserved.values()),
        pc_first=stamp(end),
        last=stamp(max(tick, pc_next)),
        gpu_h=sum(s["gpu"] for s in sessions),
        quota_h=sum(s["quota"] for s in sessions),
        sessions=sessions,
    )


def run():
    first = O / "forecast-start.json"
    if not first.exists():
        ledger = rd(L)
        (key,) = ledger["claims"]
        assert ledger["claims"][key]["owner"] == "pc"
        dump(
            first,
            dict(
                at=now(),
                pc=rd(O / "pc.json"),
                kg=rd(O / "confirm2.json"),
                claim=key,
                ledger=sha(L),
            ),
        )
    snapshot = rd(first)
    scenarios = [
        simulate(snapshot, active, m, w)
        for active in (False, True)
        for m, w in [(1.0, 0), (1.2, 0), (1.0, 7200)]
    ]
    for row in scenarios:
        print(
            {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in row.items()
                if k != "sessions"
            }
        )
    dump(
        O / "forecast.json",
        dict(source=sha(__file__), snapshot=sha(first), scenarios=scenarios),
    )


if __name__ == "__main__":
    run()
