"""Recalculate remaining wall time, separating actual RTX observations from T4 service forecasts."""

from context import rd, dump, rows, table, now
from register22 import PC, timing
from assign22 import Y, ALL, WANTED, FIRST, PLAN
from gate16 import allocate
from outlook21 import base, stamp
from queue21 import need
from extend21 import K
from datetime import datetime, timezone
import math


def epoch(iso):
    return datetime.fromisoformat(iso).timestamp()


def measured(stamp_s, main, probes, pc):
    data = {v["id"]: dict(v, stage="verified") for v in main if v["machine"] == PC}
    if "job" in pc:
        j = pc["job"]
        key = j["spec"]["id"]
        if key not in data and pc.get("state", {}).get("step"):
            state = pc["state"]
            end = stamp_s if state["stage"] == "pause" else min(stamp_s, state["at"])
            stats = timing(j, state, pc.get("events", []), end)
            data[key] = dict(j["spec"], machine=PC, stage=state["stage"])
            data[key].update(stats)
    return list(data.values()) + [dict(r, stage="probe") for r in probes]


def cost_unit(m, mesh):
    if m == "transolver":
        return mesh["nodes"]["mean"]
    return mesh["elements"]["mean"]


def laptop(t, main, probes, pc, service=1.0):
    sizes = rd(Y / "mesh/sizes.json")
    observations = measured(t, main, probes, pc)
    # Learn the wall surcharge only from useful main updates. Include all RAM holds,
    # reloading, validation and snapshot costs. Count E01's one-off failure only once.
    loss = rd(Y / "incident/state.tmp")
    cp = rd(Y / "recover22.json")
    old_trace = [x for x in loss["trace"] if x["step"] > cp["step"]]
    replay = loss["elapsed"] - cp["elapsed"] + sum(x["validation_s"] for x in old_trace)
    non_update = 0.0
    steps = 0
    for x in observations:
        if x["role"] != "main":
            continue
        deduction = (float(x["repair_s"]) + replay) if x["id"] == FIRST else 0
        non_update += max(0, float(x["wall_s"]) - float(x["seconds"]) - deduction)
        steps += int(x["updates"])
    burden = non_update / max(1, steps)
    tick = t
    projection = []
    for key in WANTED:
        s = ALL[key]
        ex, m = s["ex"], s["model"]
        mesh = sizes[ex]
        seen = next((x for x in observations if x["id"] == key), None)
        options = [
            v
            for v in observations
            if v["model"] == m and (int(v["updates"]) >= 200 or v["id"] == key)
        ]
        # Match observed work of the same model. Scale larger grids linearly,
        # never assume a smaller new grid is faster than its nearest measurement.
        size = cost_unit(m, mesh)
        ref = seen or min(
            options, key=lambda v: abs(math.log(size / cost_unit(m, sizes[v["ex"]])))
        )
        ratio = size / cost_unit(m, sizes[ref["ex"]])
        rate = float(ref["compute_s_step"]) * max(1.0, ratio)
        done = int(seen["updates"]) if seen else 0
        delay = (8000 - done) * (rate + burden) + (30 if done < 8000 else 0)
        tick += delay * service
        projection.append(
            dict(
                id=key,
                machine=PC,
                ex=ex,
                model=m,
                nodes_min=mesh["nodes"]["min"],
                nodes_max=mesh["nodes"]["max"],
                measured_updates=done,
                measured_compute_s_step=seen["compute_s_step"] if seen else "",
                measured_wall_s_step=seen["wall_s_step"] if seen else "",
                stage=seen["stage"] if seen else "reserved",
                reference=ref["id"],
                forecast_compute_s_step=rate,
                forecast_wall_s_step=rate + burden,
                remaining_s=delay * service,
                eta=stamp(tick) if done < 8000 else "",
            )
        )
    return dict(
        at=t,
        finish=tick,
        eta=stamp(tick),
        hours=(tick - t) / 3600,
        overhead_s_step=burden,
        replayed_compute_s=replay,
        observations=observations,
        planned=projection,
    )


def kaggle(t, snapshot, extra_wait=0, scale=1.0):
    # Reproduce the active queue's reservation test, not just summed GPU-seconds.
    assert snapshot["cli"] == "queued" and snapshot["signals"] == 0
    quota = snapshot["quota"]
    left = quota["allowed_s"] - quota["used_s"]
    assert quota["reserved_s"] == 0
    reset = (
        datetime.fromisoformat(quota["reset"]).replace(tzinfo=timezone.utc).timestamp()
    )
    costs, estimate = base()
    plan = rd(K / "run.json")["config"]["plan"]
    tick = t
    sessions = []
    for n in [K.name, *rd(PLAN)]:
        if n == K.name:
            lanes = plan["slots"]
            required = rd(K / "run.json")["config"]["seconds"]
        else:
            jobs = [s for s in rd(PLAN)[n][1] if s["id"] not in WANTED]
            required = need(n, jobs) + 90
            lanes = allocate(jobs, costs)[0]
        assert all(lanes)
        if tick >= reset or left < required:
            tick = max(tick, reset)
            reset += 7 * 86400
            left = quota["allowed_s"]
        assert left >= required
        # Waiting already elapsed is accounted for in the forecast origin.
        tick += 0 if n == K.name else extra_wait
        loads = [sum(map(estimate, lane)) * scale for lane in lanes]
        charged = max(loads) + 180
        tick += charged + 120
        left -= charged
        sessions.append(
            dict(
                name=n,
                main=sum(s["role"] == "main" for s in sum(lanes, [])),
                count=sum(map(len, lanes)),
                gpu_h=sum(loads) / 3600,
                quota_h=charged / 3600,
                eta=stamp(tick),
            )
        )
    assert (
        sum(a["main"] for a in sessions) == 59
        and sum(a["count"] for a in sessions) == 65
    )
    return dict(
        eta=stamp(tick),
        finish=tick,
        gpu_h=sum(a["gpu_h"] for a in sessions),
        quota_h=sum(a["quota_h"] for a in sessions),
        sessions=sessions,
    )


def compute(snapshot):
    t = epoch(snapshot["at"])
    args = (t, snapshot["main"], snapshot["probes"], snapshot["pc"])
    pc = laptop(*args)
    gpu = kaggle(t, snapshot["kg"])
    cases = []
    for wait, scale, pc_service in [
        (0, 1.0, 1.0),
        (8400, 1.0, 1.0),
        (0, 1.2, 2.4),
        (8400, 1.2, 2.4),
    ]:
        kk = kaggle(t, snapshot["kg"], wait, scale)
        pp = laptop(*args, service=pc_service)
        cases.append(
            dict(
                next_session_wait_min=wait / 60,
                gpu_scale=scale,
                pc_hours_per_day=24 / pc_service,
                pc=pp["eta"],
                kaggle=kk["eta"],
                eta=stamp(max(kk["finish"], pp["finish"])),
            )
        )
    return dict(at=snapshot["at"], laptop=pc, kaggle=gpu, scenarios=cases)


def save():
    snapshot = dict(
        at=now(),
        main=rows(Y / "validation.csv"),
        probes=rows(Y / "probes/validation.csv"),
        pc=rd(Y / "pc.json"),
        kg=rd(Y / "quota.json"),
    )
    assert (K / "progress.json").exists() and rd(K / "progress.json")[
        "state"
    ] == "queued"
    out = compute(snapshot)
    dump(Y / "eta-input.json", snapshot)
    dump(Y / "eta.json", out)
    print(out["scenarios"])
    print(
        out["laptop"]["hours"],
        out["laptop"]["overhead_s_step"],
        out["kaggle"]["quota_h"],
        out["kaggle"]["gpu_h"],
    )
    table(Y / "projection.csv", out["laptop"]["planned"])


if __name__ == "__main__":
    save()
