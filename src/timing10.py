"""Read-only schedule estimate. No credit for PC time until an assignment actually moves there."""

from context import rd
import json, datetime as dt
from roster10 import R, slug

KST = dt.timezone(dt.timedelta(hours=9))


def date(iso):
    stamp = dt.datetime.fromisoformat(iso)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.timezone.utc)
    return stamp.astimezone(KST)


def starts(path):
    result = {}
    status = path / "status.jsonl"
    if status.exists():
        for line in status.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            result.setdefault(r["state"], date(r["at"]))
    if not (path / "reads.jsonl").exists():
        return result
    with (path / "reads.jsonl").open() as log:
        for line in log:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["kind"] != "kernel":
                continue
            # lease8.py intentionally backdates issued_unix 3s to tolerate clock skew.
            for device, ordinal, step in r.get("progress") or []:
                if step or ordinal:
                    result.setdefault(
                        f"slot{device}",
                        dt.datetime.fromtimestamp(r["issued_unix"] + 3, KST),
                    )
            if "slot0" in result and "slot1" in result:
                break
    return result


def estimate(roster, quota, began, overhead_s=600, rate=1.0):
    """Run identical session constraints in a local simulation. Unknown data delays excluded."""
    allowance = quota["allowed_s"]
    available = allowance - quota["used_s"]
    reset = date(quota["reset"])
    when = began
    session_hours = gpu_hours = 0.0
    waves = []
    todo = dict(roster["waves"])
    while todo:
        wave = next(
            (
                w
                for w, x in todo.items()
                if available
                >= max(
                    allocation_floor(w, max(x["expected_s"])),
                    max(x["expected_s"]) * rate + overhead_s,
                )
                + 90
            ),
            next(iter(todo)),
        )
        job = todo.pop(wave)
        cost = max(job["expected_s"])
        minimum = allocation_floor(wave, cost)
        spend = cost * rate + overhead_s
        if minimum > allowance or spend > 42000:
            raise ValueError("window too short")
        if when >= reset or available < max(minimum + 90, spend + 90):
            when = max(when, reset)
            available = allowance
            reset += dt.timedelta(days=7)
        available -= spend
        when += dt.timedelta(seconds=spend)
        session_hours += spend / 3600
        gpu_hours += sum(job["expected_s"]) * rate / 3600
        waves.append(dict(wave=wave, end=when.isoformat()))
    return dict(
        estimated_end=when.isoformat(),
        busy_device_h=gpu_hours,
        session_h=session_hours,
        waves=waves,
    )


def allocation_floor(wave, cost):
    return int(600 + cost * (1.6 if wave in ("bend", "front") else 2.25))
