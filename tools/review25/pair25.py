"""Oracle coordinator for the two real E02 jobs. Queue after verified E08, never submit twice."""

import fcntl
import json
import os
import subprocess as sp
import time
import traceback
import uuid

import register22
from lane25 import (
    CMD,
    FIXED,
    HERE,
    JOBS,
    LEDGER,
    NEW,
    OUT,
    PLAN0,
    SSH,
    O,
    Q,
    R,
    check_gate,
    fetch,
    locked,
    remote,
    send,
    set_job,
)
from pair_policy25 import IDS, choose

from context import V, commit, dump, now, rd, rows, sha, table

NODE = CMD.replace("node25.py", "pairnode25.py")
PAIR = OUT / "pair"
FILES = [HERE / x for x in ("pair_policy25.py", "pairnode25.py")]


def observer_digest():
    # The observer already running on Windows has an extra unused stdlib import.
    canonical = (HERE / "observe25.py").read_bytes()
    original = OUT / "original_observer.py"
    assert (
        original.read_bytes().replace(b"time, struct, subprocess", b"time, subprocess")
        == canonical
    )
    return sha(original)


def make_claim(spec, code):
    app = rd(NEW)
    assert app["jobs"][spec["id"]] == spec and app["commit"] == FIXED
    assert app["files"]["kaggle.zip"] == PLAN0["zip_sha256"]
    setup = rd(OUT / "setup.json")
    app["files"].update(
        {
            "node25.py": setup["worker"],
            "memory25.py": setup["meter"],
            "adapt19.py": sha(Q / "adapt19.py"),
            "observe25.py": observer_digest(),
            **{p.name: sha(p) for p in FILES},
        }
    )
    k = spec["id"]
    session = str(uuid.uuid4())
    app.update(
        launcher=code,
        trial="paired-E02",
        examples={"E02": app["examples"]["E02"]},
        jobs={k: spec},
        pc_owner=k,
        session=session,
        policy="live25",
    )
    folder = OUT / k
    folder.mkdir()
    (O / k).mkdir()
    manifest = folder / "manifest.json"
    dump(manifest, app)
    digest = sha(manifest)
    target = OUT / ("approved25-" + str(uuid.UUID(digest[:32])) + ".json")
    target.write_bytes(manifest.read_bytes())
    send([target])
    return dict(session=session, digest=digest, spec=spec)


def baselines(ex, cases):
    p = V / "out/review16/baselines" / ex
    verify = rd(p / "verified.json")
    assert verify["details"] == sha(p / "cases.csv") and verify["val"] == len(cases)
    for n in ("zero", "train_mean", "matched_mean"):
        assert {r["id"] for r in rows(p / "cases.csv") if r["model"] == n} == set(cases)
    return verify["scores"]


def actual_events(events, planned):
    return [x for x in events if x["kind"] != "pause" or x["attempt"] not in planned]


def collect(k, claim, record):
    log = OUT / k
    work = O / k
    fetch(
        work,
        k,
        [
            "run.json",
            "result.json",
            "state.json",
            "checkpoint.pt",
            "fields.pt",
            "timing22.jsonl",
        ],
    )
    job = rd(work / "run.json")
    result = rd(work / "result.json")
    assert job == rd(log / "started.json") and job["session"] == claim["session"]
    assert not job["time_comparable"] and not job["solo"]
    assert sha(OUT / "verify25.py") == rd(OUT / "setup.json")["verify"]
    sp.run(
        [
            os.environ["TORCHPY"],
            "-Bu",
            str(OUT / "verify25.py"),
            str(work),
            str(log / "manifest.json"),
            claim["session"],
        ],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH=str(V / "tools/review16") + ":" + os.environ["TORCHPATH"],
        ),
        cwd=V,
        check=True,
    )
    dump(work / "started.json", job)
    events = [json.loads(l) for l in (work / "timing22.jsonl").read_text().splitlines()]
    actual = actual_events(events, record["planned"])
    timing = register22.timing(
        job,
        dict(
            step=result["updates"],
            elapsed=result["seconds"],
            validation_s=result["validation_s"],
        ),
        actual,
        result["ended"],
    )
    assert timing["ram_stops"] == record["holds"]
    timing.update(
        solo=False,
        time_comparable=False,
        trial_pauses=len(record["planned"]),
        verified=sha(work / "verified.json"),
        **baselines("E02", [v["id"] for v in result["validation"]]),
    )
    register22.RUNS = OUT / "runs"
    signed = register22.ensure_run(k, "RTX3060", job, work / "started.json")
    row = register22.record_validation(
        rd(signed), result, rd(work / "verified.json")["scored"], timing
    )
    table(log / "validation.csv", [row])
    dump(log / "cost.json", timing)
    set_job(k, "verified", score=row)
    return row


def status():
    return json.loads(sp.check_output(SSH + [NODE + " status"], timeout=25))


def observe(proc, claims):
    done = set()
    while True:
        time.sleep(5)
        try:
            snap = status()
        except (sp.SubprocessError, ValueError):
            continue
        if snap:
            dump(PAIR / "status.json", snap)
        for k, claim in claims.items():
            if k in done:
                continue
            log = OUT / k
            if not (log / "started.json").exists() or any(
                (d / "STOP").exists() for d in [log, PAIR, OUT, O, R, Q]
            ):
                try:
                    st = json.loads(
                        sp.check_output(
                            remote("status", claim["digest"], k), timeout=35
                        )
                    )
                except (sp.SubprocessError, ValueError):
                    continue
                if "job" not in st:
                    continue
                job = st["job"]
                assert (
                    job["session"] == claim["session"]
                    and job["spec"] == claim["spec"]
                    and job["manifest"] == claim["digest"]
                )
                if not (log / "started.json").exists():
                    dump(log / "started.json", job)
                    set_job(
                        k,
                        "training",
                        run_id=job["run_id"],
                        started=job["started"],
                        free=job["available"],
                    )
                if (
                    any((d / "STOP").exists() for d in [log, PAIR, OUT, O, R, Q])
                    and not st["stop"]
                    and not (log / "sent.json").exists()
                ):
                    dump(log / "sent.json", dict(at=now(), session=claim["session"]))
                    sp.run(
                        remote("stop", claim["digest"], k, claim["session"]),
                        timeout=30,
                        check=True,
                    )
            if snap and snap["jobs"][k]["done"]:
                collect(k, claim, snap["jobs"][k])
                done.add(k)
        if done == set(IDS) and snap["phase"] == "complete":
            assert proc.poll() in (0, 255, None)
            dump(
                PAIR / "verified.json",
                dict(
                    at=now(),
                    decision=snap["decision"],
                    verified={k: sha(O / k / "verified.json") for k in IDS},
                ),
            )
            return
        if proc.poll() is not None and proc.returncode != 255 and proc.returncode:
            raise RuntimeError("nonzero supervisor exit")
        if proc.returncode == 255 and (not snap or time.time() - snap["t"] > 240):
            raise RuntimeError("uncertain SSH state: never resubmit")


def main():
    mutex = (O / "pc-single.lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX)
    assert (OUT / "first_wave.json").exists() and not (OUT / "issue.json").exists()
    original = rd(LEDGER)
    assert all(
        original["jobs"][s["id"]]["stage"] in ("verified", "investigate")
        for s in JOBS.values()
    )
    specs = choose(original)
    assert not any((O / k).exists() or (OUT / k).exists() for k in IDS)
    check_gate()
    PAIR.mkdir()
    code = commit()
    send(FILES)
    claims = {s["id"]: make_claim(s, code) for s in specs}
    path = PAIR / "pair-claims25.json"
    dump(path, claims)
    send([path])
    assert not status()
    for k, claim in claims.items():
        remote_job = json.loads(
            sp.check_output(remote("status", claim["digest"], k), timeout=35)
        )
        assert not remote_job["stop"] and not remote_job["exists"]
    check_gate()
    with locked() as q:
        assert choose(q) == specs
        assert not any(
            (p / "STOP").exists() for p in [OUT, PAIR, O, R, Q, *[OUT / k for k in IDS]]
        )
        for k, c in claims.items():
            q["jobs"][k].update(
                stage="paired",
                session=c["session"],
                manifest=c["digest"],
                solo=False,
                time_comparable=False,
            )
    dump(
        PAIR / "start.json",
        dict(at=now(), code=code, claims=sha(path), source=sha(__file__)),
    )
    with (PAIR / "worker.log").open("xb") as log:
        proc = sp.Popen(
            SSH + [NODE + " run " + sha(path)],
            stdin=sp.DEVNULL,
            stdout=log,
            stderr=sp.STDOUT,
        )
    observe(proc, claims)


if __name__ == "__main__":
    assert __debug__
    try:
        main()
    except BaseException:
        dump(OUT / "pair-issue.json", dict(at=now(), trace=traceback.format_exc()))
        raise
