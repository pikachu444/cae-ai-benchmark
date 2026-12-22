"""One fenced E08 lane. Keep a separate ledger for four IDs from the stopped legacy session."""

import fcntl
import json
import os
import statistics
import subprocess as sp
import time
import uuid

from assign22 import NEW, Y, active
from build24 import HERE, SUPPORTED, source
from guard24 import K, Q, proof
from laptop21 import ENTRY, HOST, SSH
from local16 import data
from owners21 import ALL, FIXED, L, O, R, locked, refresh
from register22 import pc_entry

from context import V, commit, dump, now, rd, rows, sha, table

PLAN0 = rd(K / "run.json")["config"]["plan"]
CRASH = {s["id"]: s for s in sum(PLAN0["slots"], [])}
JOBS = {
    s["model"]: s
    for s in [*ALL.values(), *CRASH.values()]
    if s["ex"] == "E08" and s["role"] == "main"
}
EARLY = "r16-p1_dynamic-transolver-E07-s41"
GH = O / EARLY / "verified.json"
ROUTE = Q / "lane.json"
PC = ENTRY.replace("node21.py", "node24.py")
OLD = V / "out/review20/lite-5M"
BAS = V / "out/review16/baselines/E08"


def baseline():
    assert sha(BAS / "cases.csv") == rd(BAS / "verified.json")["details"]
    return {
        n: statistics.mean(
            float(r["relative_pct"]) for r in rows(BAS / "cases.csv") if r["model"] == n
        )
        for n in ["zero", "train_mean", "matched_mean"]
    }


def send(files):
    s = "cd CAE-Oracle/review20\n"
    for p in files:
        s += f"put {p} {p.name}.part\nrename {p.name}.part {p.name}\n"
    sp.run(
        ["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", HOST],
        input=s,
        text=True,
        check=True,
        timeout=90,
    )


def remote(cmd, digest, *args, timeout=45):
    return json.loads(
        sp.check_output(SSH + [" ".join((PC, cmd, digest, *args))], timeout=timeout)
    )


def manifest(key, spec, peak):
    a = rd(NEW)
    assert a["commit"] == FIXED and a["files"]["kaggle.zip"] == PLAN0["zip_sha256"]
    root = data("E08")
    receipt = rd(R / "datasets/dynamic/receipt.json")
    assert (
        sha(root / "ready.json") == receipt["manifest"]
        and receipt["sha256"] == PLAN0["data"]["sha256"]
    )
    meta = rd(root / "E08.json")
    files = rd(root / "ready.json")
    selected = {
        k + ".pt": files[k + ".pt"] for k in ["E08", *meta["train"], *meta["val"]]
    }
    for name in ("node24.py", "adapt19.py"):
        a["files"][name] = sha(Q / name)
    e = dict(
        group="dynamic",
        train=meta["train"],
        val=meta["val"],
        geometry={},
        files=selected,
        data=receipt["sha256"],
    )
    a.update(
        examples={"E08": e},
        jobs={key: spec},
        peak={spec["model"]: peak},
        launcher=rd(Q / "setup.json")["code"],
    )
    path = Q / key / "manifest.json"
    dump(path, a)
    digest = sha(path)
    target = Q / ("approved24-" + str(uuid.UUID(digest[:32])) + ".json")
    target.write_bytes(path.read_bytes())
    send([target])
    return digest


def prior():
    job = rd(OLD / "run.json")
    r = rd(OLD / "result.json")
    assert job["spec"] == JOBS["lite-5M"] and job["limit"] == r["step"] == 200
    assert (
        rd(OLD / "verified.json")["result"] == sha(OLD / "result.json")
        and sha(OLD / "run.json") == r["config"]
    )
    assert (
        rd(V / "tools/review20/policy.json")["application_sha256"]
        == PLAN0["zip_sha256"]
    )
    return r


def setup():
    assert __debug__ and not ROUTE.exists() and set(JOBS) == set(SUPPORTED)
    from protocol7 import require_authorized
    from roster10 import P
    from dispatch10 import PROOF

    for model, s in JOBS.items():
        require_authorized(rd(P), model, "main", kaggle=False, verified_stop=rd(PROOF))
        assert (s["updates"], s["batch"], s["seed"]) == (8000, 1, 41)
    assert proof()["operator_stop"]
    assert prior()["peak_working_set"] == rd(NEW)["peak"]["lite-5M"]
    assert 20.88 < baseline()["matched_mean"] < 20.89
    (Q / "node24.py").write_text(source())
    (Q / "adapt19.py").write_bytes((HERE.parent / "review19/adapt19.py").read_bytes())
    dump(
        Q / "setup.json",
        dict(
            code=commit(),
            node=sha(Q / "node24.py"),
            adapt=sha(Q / "adapt19.py"),
            prior=sha(OLD / "result.json"),
            time=now(),
            base=baseline(),
        ),
    )
    send([Q / "node24.py", Q / "adapt19.py"])
    with locked() as q:
        assert active(q) in (None, EARLY) and not any(
            c["owner"] == "kaggle" for c in q["claims"].values()
        )
        for s in JOBS.values():
            key = s["id"]
            if key not in CRASH:
                assert key in ALL and key not in q["claims"]
                q["claims"][key] = dict(owner="review24", session=None, at=now())
        refresh(q)
        assert not set(sum(q["remaining_for_kaggle"].values(), [])).intersection(
            s["id"] for s in JOBS.values()
        )
        dump(
            ROUTE,
            dict(
                at=now(),
                prior=sha(L),
                schedule=list(SUPPORTED),
                quarantined=list(CRASH),
                models={m: dict(spec=JOBS[m], stage="reserved") for m in SUPPORTED},
                next_kaggle=[],
            ),
        )
    print(now(), "E08 reserved, existing E07 untouched", flush=True)


def save(model, stage, **kwargs):
    ledger = rd(ROUTE)
    ledger["at"] = now()
    ledger["models"][model].update(stage=stage, **kwargs)
    if stage == "next_kaggle":
        assert JOBS[model]["id"] not in ledger["next_kaggle"]
        ledger["next_kaggle"].append(JOBS[model]["id"])
    dump(ROUTE, ledger)
    print(now(), model, stage, flush=True)


def check_gate():
    stamp = proof()
    assert not any((p / "STOP").exists() for p in [Q, O, R, Y])
    assert not (K / "verified.json").exists()
    assert rd(Q / "setup.json")["node"] == sha(Q / "node24.py")
    assert sha(HERE.parent / "review19/adapt19.py") == rd(Q / "setup.json")["adapt"]
    ledger = rd(L)
    assert active(ledger) is None
    for model, s in JOBS.items():
        if s["id"] not in CRASH:
            assert ledger["claims"][s["id"]]["owner"] == "review24"
    return stamp


def get_files(folder, key, files):
    cmd = (
        "cd CAE-Oracle/review20/main24/"
        + key
        + "\n"
        + "".join("get " + f + "\n" for f in files)
    )
    sp.run(
        ["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", HOST],
        input=cmd,
        text=True,
        check=True,
        timeout=900,
        cwd=folder,
    )


def finish(key, digest, session, probe):
    work = Q / key if probe else O / key
    log = Q / key
    names = ["state.json", "run.json", "result.json", "timing22.jsonl"]
    if not probe:
        names += ["checkpoint.pt", "fields.pt"]
    get_files(work, key, names)
    job = rd(work / "run.json")
    assert (
        job == rd(log / "observed.json")
        and job["session"] == session
        and job["manifest"] == digest
    )
    r = rd(work / "result.json")
    state = rd(work / "state.json")
    assert state["result_sha256"] == sha(work / "result.json")
    assert r["config_sha256"] == sha(work / "run.json") and r["run_id"] == job["run_id"]
    if not probe:
        # The prior Kaggle reservation is immutable. Write the new scored row under review24 only.
        import register22

        dump(work / "started.json", job)
        sp.run(
            [
                os.environ["TORCHPY"],
                "-Bu",
                str(HERE.parent / "review21/score21.py"),
                str(work),
                str(log / "manifest.json"),
                session,
            ],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                PYTHONPATH=str(HERE.parent / "review16")
                + ":"
                + os.environ["TORCHPATH"],
            ),
            cwd=V,
            check=True,
        )
        register22.RUNS = Q / "runs"
        verified = sha(work / "verified.json")
        row = pc_entry(key, dict(session=session, verified=verified))
        row.update(baseline(), verified=verified)
        table(log / "validation.csv", [row])
        return row
    assert (
        state["stage"] == "measured"
        and r["updates"] == state["step"] == 200
        and len(r["trace"]) == 1
    )
    return r


def fits(available, peak):
    return peak > 0 and available - peak >= 500_000_000


def acceptable(row):
    return row["case_pct"] < row["matched_mean"]


def launch(model, probe, peak=0):
    s = JOBS[model]
    key = ("probe24-" if probe else "") + s["id"]
    log = Q / key
    log.mkdir()
    if not probe:
        (O / key).mkdir()
    digest = manifest(key, s, peak)
    sess = str(uuid.uuid4())
    check_gate()
    status = remote("status", digest, key)
    assert not status["stop"] and not status["exists"]
    free = status["free"]
    if not probe and not fits(free, peak):
        save(model, "next_kaggle", available=free, reason="admission")
        return None
    assert not probe or free >= 768 * 2**20
    save(
        model,
        "measuring" if probe else "dispatch",
        session=sess,
        manifest=digest,
        available=free,
    )
    with (log / "launch.log").open("xb") as out:
        proc = sp.Popen(
            SSH + [" ".join([PC, "run", digest, key, sess])],
            stdin=sp.DEVNULL,
            stdout=out,
            stderr=sp.STDOUT,
        )
    while True:
        time.sleep(4)
        code = proc.poll()
        if code == 73:
            refusal = rd(log / "launch.log")
            assert not refusal["started"] and not fits(refusal["available"], peak)
            save(
                model,
                "next_kaggle",
                reason="windows_admission",
                available=refusal["available"],
            )
            return None
        try:
            status = remote("status", digest, key)
        except (sp.SubprocessError, ValueError):
            print(now(), "connection check only", key, flush=True)
            time.sleep(10)
            continue
        if "job" not in status:
            if code is not None:
                raise RuntimeError("entry unconfirmed")
            continue
        job = status["job"]
        assert job["spec"] == s and job["session"] == sess and job["manifest"] == digest
        if not (log / "observed.json").exists():
            dump(log / "observed.json", job)
            save(
                model,
                "probe" if probe else "training",
                start=job["started"],
                available=job["available"],
                run_id=job["run_id"],
            )
        dump(Q / "pc.json", dict(at=now(), key=key, **status))
        if (
            any((p / "STOP").exists() for p in [Q, O, R, Y, log])
            and not (log / "sent.json").exists()
            and not status["stop"]
        ):
            dump(log / "sent.json", dict(at=now(), session=sess))
            sp.run(
                SSH + [" ".join((PC, "stop", digest, key, sess))],
                check=True,
                timeout=30,
            )
        state = status.get("state", {})
        if state.get("stage") in ("measured", "complete"):
            if code is None:
                proc.wait(timeout=90)
            return finish(key, digest, sess, probe)
        if code == 75 and probe and state.get("stage") == "pause":
            save(
                model,
                "next_kaggle",
                reason="measurement_below_512MiB",
                lower_bound=state["peak_working_set"],
            )
            return None
        if code is not None and code != 255:
            get_files(log, key, ["worker-0.log"])
            raise RuntimeError(f"worker exit {code}")
        if (
            code == 255
            and state.get("stage") != "pause"
            and time.time() - state.get("at", job["started"]) > 240
        ):
            raise RuntimeError("no heartbeat, reservation retained")
        time.sleep(5)


def run():
    # One controller only. Never automatically retry an unknown process.
    lock = (O / "pc-single.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    assert GH.exists() and sha(GH) == rd(L)["claims"][EARLY]["verified"]
    # The retiring process publishes this receipt just after dropping its lock.
    for _ in range(100):
        if rd(Y / "pc.json").get("error") == "InterruptedError":
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("retirement receipt missing")
    assert (
        (Y / "runs/r16-p1_dynamic-transolver-E04-s41/STOP")
        .read_text()
        .startswith("review24 handoff")
    )
    for m in SUPPORTED:
        row = rd(ROUTE)["models"][m]
        if row["stage"] in ("verified", "investigate", "next_kaggle"):
            continue
        assert row["stage"] == "reserved"
        check_gate()
        p = prior() if m == "lite-5M" else launch(m, True)
        if p is None:
            continue
        peak = p["peak_working_set"]
        measurement = {
            k: p[k]
            for k in [
                "peak_pagefile",
                "peak_working_set",
                "peak_allocated",
                "peak_reserved",
                "seconds",
                "validation_s",
                "run_id",
            ]
        }
        save(m, "measured", measurement=measurement)
        row = launch(m, False, peak)
        if row is not None:
            save(m, "verified" if acceptable(row) else "investigate", score=row)
    report = rd(ROUTE)
    dump(
        Q / "handoff.json",
        dict(
            at=now(),
            proof=check_gate(),
            priority=report["next_kaggle"],
            blocked=[
                m for m, r in report["models"].items() if r["stage"] == "investigate"
            ],
            ledger=sha(ROUTE),
        ),
    )


if __name__ == "__main__":
    import sys
    import traceback

    assert __debug__
    if sys.argv[1:] == ["setup"]:
        setup()
    elif sys.argv[1:] == ["run"]:
        try:
            run()
        except Exception as exc:
            dump(
                Q / "issue.json",
                dict(
                    at=now(),
                    kind=type(exc).__name__,
                    frames=[
                        (x.name, x.lineno)
                        for x in traceback.extract_tb(exc.__traceback__)
                    ],
                ),
            )
            raise
    else:
        raise ValueError("setup or run")
