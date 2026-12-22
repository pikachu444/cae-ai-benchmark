"""Windows working set, committed memory, hard misses and cost. Never export app names or PIDs."""

import json
from statistics import median
from pathlib import Path
from pair_policy25 import FaultWatch


def stream(path):
    with Path(path).open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)


def overlap(before, after):
    # Keep initial rank. A process dropping out of the top five is not evidence it exited.
    final = {(pid, name): ws for ws, pid, name in after["top"]}
    deltas = []
    for ws, pid, name in before["top"]:
        end = final.get((pid, name))
        deltas.append(end - ws if end is not None else None)
    return deltas


def timeslices(frames, key, started=None, ended=None):
    scope = [
        (i, row, row["jobs"][key])
        for i, row in enumerate(frames)
        if key in row["jobs"]
        and "private" in row["jobs"][key]
        and (started is None or row["t"] >= started)
        and (ended is None or row["t"] < ended)
    ]
    if not scope:
        return {}
    i, first, _ = scope[0]
    before = frames[i - 1] if i else first
    if started:
        before = next((x for x in reversed(frames[:i]) if x["t"] < started), before)
    last = scope[-1][1]
    training = [
        (x, s) for _, x, s in scope if s.get("s_step") and s["stage"] == "training"
    ]
    slow = [s["s_step"] for x, s in training if s["hard_s"] >= 10]
    quiet = [s["s_step"] for x, s in training if s["hard_s"] < 10]
    speed = [s["s_step"] for x, s in training]
    gpu = [x["gpu"][0] for x, s in training if x.get("gpu")]
    watch = FaultWatch()
    alerts = []
    for _, x, s in scope:
        if watch.alert(x["t"], x["hard_s"]):
            alerts.append(x["t"])

    def med(values):
        return median(values) if values else None

    app = overlap(before, last)
    summary = dict(
        ticks=len(scope),
        from_unix=first["t"],
        to_unix=last["t"],
        prior_to_launch=bool(started and before["t"] < started),
        reference_time=before["t"],
        pre_available=before["free"],
        available_min=min(x["free"] for _, x, _ in scope),
        task_peak_bytes=max(s["private"] for _, x, s in scope),
        task_median_ws=median(s["ws"] for _, x, s in scope),
        compression_delta=last["compression_ws"] - before["compression_ws"],
        pagefile_delta=last["pagefile_used"] - before["pagefile_used"],
        other_ws_delta=last["other_private_ws"] - before["other_private_ws"],
        rank_deltas=app,
        matched=len([d for d in app if d is not None]),
        system_hard_med_s=med(
            [x["hard_s"] for _, x, s in scope if x["hard_s"] is not None]
        ),
        task_hard_med_s=med([s["hard_s"] for x, s in training]),
        sustained_alerts=len(alerts),
        cpu_core_med=med([s["cpu_s"] for x, s in training]),
        logical_read_s=med([s["read_s"] for x, s in training]),
        gpu_med=gpu and median(gpu) or None,
        s_step_median=med(speed),
        quiet_n=len(quiet),
        busy_n=len(slow),
        busy_s=med(slow),
        quiet_s=med(quiet),
        ratio=med(slow) / med(quiet) if len(slow) >= 2 and len(quiet) >= 2 else None,
    )
    return summary


def breakdown(path):
    values = {}
    for e in stream(path):
        if e["kind"] == "cpu_times":
            values[e["attempt"]] = e
    if not values:
        return {}
    totals = {
        k: sum(v[k] for v in values.values())
        for k in ["case", "inputs", "load", "update"]
    }
    assert 0 < totals["load"] <= totals["case"] <= totals["update"]
    return dict(
        read_pct=100 * totals["load"] / totals["update"],
        preprocessing_pct=100
        * (totals["case"] - totals["load"] + totals["inputs"])
        / totals["update"],
        update=totals["update"],
    )
