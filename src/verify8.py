"""Read-only endpoint verification. No Kaggle API calls, no kernel control, no model execution."""

from context import V, rd, sha, rows
import statistics, math, json
from budget8 import count

ROOT = V / "out/review8"
EXAMPLES = ("E03", "E07", "E10")


def checked():
    info, jobs = count()
    assert not info["auto_submit"] and not rd(V / "conf/decision_v8.json")["approval"]["full_training"]
    raw = []
    total = 0
    last = None
    cpu = None
    for label in ("stop-proof", "lite-clock", "physics-clock"):
        folder = ROOT / f"cae-p1-{label}-v8"
        dest = folder / "received"
        remote = rd(folder / "remote.json")
        record = rd(folder / "run.json")
        identity = rd(dest / "identity.json")
        plan = record["config"]["plan"]
        proof = rd(folder / "verified.json")
        assert remote["is_private"] and not remote["enable_tpu"] and remote["enable_internet"]
        assert remote["current_version_number"] == 1 and remote["enable_gpu"] == (label != "stop-proof")
        assert (
            rd(folder / "terminal.json")["state"] == "complete"
            and rd(folder / "closed.json")["restored"]
        )
        assert identity["commit"] == record["code"] and plan["run_id"] == identity["run_id"]
        assert sha(folder / "private/probe.py") == rd(folder / "attempt.json")["source"]
        before = rd(folder / "before.json")
        after = rd(folder / "after.json")
        assert last is None or before["used_s"] == last
        assert before["reset"] == after["reset"] and before["reserved_s"] == after["reserved_s"] == 0
        delta = after["used_s"] - before["used_s"]
        last = after["used_s"]
        total += delta
        events = [json.loads(line) for line in (dest / "events.jsonl").read_text().splitlines()]
        requests = [
            r
            for r in map(json.loads, (folder / "reads.jsonl").read_text().splitlines())
            if r["kind"] == "kernel"
        ]
        assert all(r["run_id"] == identity["run_id"] for r in requests)
        assert events[0] == identity and requests[0]["state"] == "RUN"
        if label == "stop-proof":
            cpu = folder / "verified.json"
            r = rd(dest / "termination.json")
            assert (
                r["session"] == identity["session"]
                and r["reason"] == "operator_stop"
                and r["steps"] == 10
            )
            assert proof["artifact_sha256"] == sha(dest / "termination.json")
            assert rd(dest / "counter.json") == dict(count=10, sum=55, devices=[])
            assert (
                requests[-1]["state"] == "STOP"
                and requests[0]["issued_unix"] + 3
                < rd(folder / "STOP")["unix"]
                < requests[-1]["issued_unix"] + 3
            )
            assert delta == 0 and events[-1]["event"] == "exit"
        else:
            assert plan["proof_sha"] == sha(cpu) and 0 < delta <= record["config"]["seconds"] * 2
            assert all(q["state"] == "RUN" for q in requests)
            result = rd(dest / "timing.json")
            assert (
                result["session"] == identity["session"]
                and result["reason"] == "measured"
                and not result["failures"]
            )
            assert proof["artifact"] == sha(dest / "timing.json")
            assert result["steps"] == len(plan["models"]) * 60 and plan["warm"] == 4
            assert rd(dest / "hardware.json")["device"] == "Tesla T4"
            polls = [e["step"] for e in events if e["event"] == "continue"] + [result["steps"]]
            assert (
                polls[0] == 0
                and max(b - a for a, b in zip(polls, polls[1:])) <= 10
                and len(polls) == len(requests) + 1
            )
            assert [e["model"] for e in events if e["event"] == "measured"] == [
                r["model"] for r in result["results"]
            ]
            for row in result["results"]:
                times = row["seconds"]
                assert (
                    row["steps"] == len(times) == 20
                    and row["batch"] == 1
                    and all(0 < x < 100 for x in times)
                )
                assert row["median_s"] == statistics.median(times[4:]) and row[
                    "mean_s"
                ] == statistics.mean(times[4:])
                raw.append(row)
        print(
            label,
            record["code"][:12],
            round(delta, 6),
            "quota seconds",
            len(requests),
            "authorized reads",
        )
    assert total <= 3600 and len(raw) == 18
    for name in sorted({r["model"] for r in raw}):
        cases = {r["example"]: r for r in raw if r["model"] == name}
        assert set(cases) == set(EXAMPLES) and sum(r["steps"] for r in cases.values()) == 60
        print(
            name,
            *[round(cases[x]["median_s"], 5) for x in EXAMPLES],
            round(max(r["peak_mib"] for r in cases.values())),
        )
    print(
        "GPU quota delta",
        round(total, 6),
        "hours",
        round(total / 3600, 6),
        "remaining hours",
        round((after["allowed_s"] - last) / 3600, 5),
    )
    sec = sum(r["median_s"] for r in raw)
    print(
        "Measured 18 cells per 1,000 common updates",
        round(sec * 1000 / 3600, 5),
        "GPU-h. Including their LR probes",
        round(sec * 1300 / 3600, 5),
    )
    print(info)
    return raw


if __name__ == "__main__":
    checked()
