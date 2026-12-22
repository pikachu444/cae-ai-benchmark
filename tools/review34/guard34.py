"""Retire only the next dispatch of resume29, never signal its live child.

The old queue exposes a local boundary flag. lane25.launch observes different
stop files during training. Preserve the two planned exits and take the same
exclusive locks before the one already assigned, unchanged AR job.
"""

from context import V, rd, dump, record, now, sha, commit
from contextlib import contextmanager
import fcntl
import os
import sys
import time
import traceback

D = V / "out/review34"
RULE = V / "docs/PROTOCOL34.md"
PIN = "75eca956fcfa32151a359fc14d8321dc814d5ce0040d122d0037f5ebe1cd5c63"
PC = V / "out/review25"
P = V / "out/review29"
C = P / "continuation"
BOUNDARY = C / "STOP"
GATE = V / "out/review30"
GEO = "z29-r16-p1_dynamic-geotransolver-E08-s41"
AR = "r16-p1_dynamic-meshgraphnet_ar-E08-s41"
TRANS = "z29-r16-p1_dynamic-transolver-E08-s41"
LOCK = D / "relinquish"


@contextmanager
def mutex(path, wait=False):
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def require_live(q, state):
    jobs = q["jobs"]
    current = jobs[GEO]
    assert current["stage"] == "training" and current["owner"] == "pc"
    assert (
        state["key"] == GEO
        and state["state"]["run_id"] == current["run_id"]
        and not state["stop"]
    )
    assert 0 < state["state"]["step"] < 8000
    for k in (TRANS, AR):
        x = jobs[k]
        assert (
            x["owner"] == "pc"
            and x["stage"] == "fit"
            and not x.get("session")
            and not x.get("score")
        )
    assert "lr34" not in q


def planned(doc, source):
    trace = doc["trace"]
    return (
        trace.strip().endswith("RuntimeError: STOP")
        and "in forbid" in trace
        and source + ".py" in trace
    )


def hold():
    import resume29 as r

    r.configure()
    assert sha(RULE) == PIN and r.signed()["operator_stop"]
    assert r.ORDER[0:2] == ("geotransolver", "transolver")
    assert r.ROOT == C and r.twin.JOBS[r.ORDER[1]]["id"] == TRANS
    assert not list(P.glob("issue-*.json"))
    assert rd(GATE / "transition.json")["action"] == "waiting_for_e08_gate"
    assert C not in (PC, PC / GEO, r.single.O, r.single.Q, r.single.R)
    assert not any((p / k).exists() for p in (PC, r.single.O) for k in (AR, TRANS))
    with r.single.locked() as q:
        state = rd(PC / "pc.json")
        require_live(q, state)
        info = record(
            LOCK,
            dict(
                rule=PIN,
                roster=sha(r.PLAN),
                run_id=q["jobs"][GEO]["run_id"],
                step=state["state"]["step"],
                resume=sha(r.__file__),
                next=AR,
            ),
        )
        with BOUNDARY.open("x") as f:
            f.write("review34 queue-only handoff " + sha(LOCK / "run.json") + "\n")
        q["lr34"] = dict(
            stage="await_geo",
            next=AR,
            rule=PIN,
            owner="pc",
            at=now(),
            boundary=sha(BOUNDARY),
            code=info["code"],
        )
        print(now(), "queued after active Geo", state["state"]["step"], flush=True)


def await_exit():
    # No second dispatch can acquire any of these locks until the original
    # processes release them. A different error is never treated as success.
    until = time.monotonic() + 40
    while not list(P.glob("issue-resume-*.json")) and time.monotonic() < until:
        time.sleep(0.4)
    issues = list(P.glob("issue-*.json"))
    assert len(issues) == 1 and issues[0].name.startswith("issue-resume-")
    msg = rd(issues[0])
    assert (
        planned(msg, "resume29")
        and "in main_e08" in msg["trace"]
        and "in signed" in msg["trace"]
    )
    barrier = rd(GATE / "transition.json")
    assert barrier["action"] == "blocked" and planned(barrier, "transition30")
    return issues[0]


def check_closed(k, q):
    import resume29 as r

    j = q["jobs"][k]
    assert j["owner"] == "pc" and j["stage"] in ("verified", "investigate")
    work = r.single.O / k
    assert (
        j["run_id"] == rd(work / "result.json")["run_id"]
        and rd(work / "result.json")["updates"] == 8000
    )
    assert j["score"]["verified"] == sha(work / "verified.json")
    assert (
        j["session"] == rd(work / "run.json")["session"]
        and sha(PC / k / "manifest.json") == j["manifest"]
    )
    return j["score"]["verified"]


def launch_ar():
    import resume29 as r

    r.configure()
    with (
        mutex(r.single.O / "pc-single.lock", True),
        mutex(P / "resume.lock", True),
        mutex(GATE / "transition.lock", True),
    ):
        issue = await_exit()
        with r.single.locked() as q:
            v = q["lr34"]
            assert v["stage"] == "await_geo" and v["rule"] == sha(RULE) == PIN
            assert v["boundary"] == sha(BOUNDARY)
            assert (
                check_closed(GEO, q)
                and q["jobs"][GEO]["run_id"]
                == rd(LOCK / "run.json")["config"]["run_id"]
            )
            assert rd(PC / "pc.json")["state"]["stage"] == "complete"
            assert not any(
                (p / k).exists() for p in (PC, r.single.O) for k in (AR, TRANS)
            )
            for k in [AR, TRANS]:
                j = q["jobs"][k]
                assert (
                    j["owner"] == "pc" and j["stage"] == "fit" and not j.get("session")
                )
            for path in [issue, BOUNDARY]:
                saved = LOCK / path.name
                assert not saved.exists()
                os.rename(path, saved)
            dump(
                LOCK / "receipt.json",
                dict(
                    at=now(),
                    exit=sha(LOCK / issue.name),
                    bridge=sha(GATE / "transition.json"),
                    geo=check_closed(GEO, q),
                    gate=sha(LOCK / "STOP"),
                ),
            )
            v.update(stage="ar_only", at=now(), closed=sha(LOCK / "receipt.json"))
        assert r.signed()["operator_stop"]
        spec = r.twin.JOBS["meshgraphnet_ar"]
        assert q["jobs"][AR]["spec"] == spec and spec["id"] == AR
        print(now(), "single AR", spec, flush=True)
        score = r.single.launch(spec, False)
        with r.single.locked() as q:
            job = q["jobs"][AR]
            assert job["stage"] == "training" and job["owner"] == "pc"
            reason = r.anomaly(q["jobs"], AR, score)
            if not r.single.acceptable(score):
                reason = "E08 matched baseline"
            job.update(
                stage="investigate" if reason else "verified",
                score=score,
                closed_at=now(),
            )
            if reason:
                job.update(reason=reason)
                q.setdefault("model_hold", {})[spec["model"]] = dict(
                    id=AR, at=now(), reason=reason
                )
            q["lr34"].update(stage="pilot", at=now(), ar=check_closed(AR, q))
        dump(
            D / "ar.json",
            dict(
                at=now(),
                code=commit(),
                verified=check_closed(AR, q),
                run_id=job["run_id"],
                reason=reason,
            ),
        )
        print(now(), "closed", score["case_pct"], reason, flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--after-geo"]
    with mutex(D / "handoff.lock"):
        try:
            hold()
            launch_ar()
        except Exception:
            dump(
                D / "handoff-incident.json",
                dict(at=now(), trace=traceback.format_exc()),
            )
            raise
