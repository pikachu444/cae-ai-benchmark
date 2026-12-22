"""Locked GTX/RTX laptop pilot sequence. Uses no CPU training and never resubmits a pilot."""

import fcntl
import json
import os
import shutil
import subprocess as sp
import sys
import time
import traceback
from pathlib import Path

from build27 import verify
from decision27 import decide, names
from lane25 import (
    HOST,
    JOBS,
    LEDGER,
    OUT,
    O,
    Q,
    R,
    acceptable,
    check_gate,
    launch,
    locked,
    set_job,
)
from pair25 import baselines
from setup27 import CPU, GPU, RULE, D, prepare, remote, validate

from context import V, dump, now, rd, sha, table


def preflight(seed):
    ready = rd(D / f"ready-{seed}.json")
    assert sha(RULE) == ready["rule"]
    assert (D / "verify27.py").read_text() == verify()
    assert ready["approval"] == {
        k: sha(GPU / k / "manifest.json") for k, _, _ in names(seed)
    }
    for k, ex, arm in names(seed):
        p = rd(GPU / k / "manifest.json")
        assert (
            p["experiment"]["arm"] == arm
            and p["experiment"]["initial"] == ready["checks"][ex]["initial"]
        )
        assert p["experiment"]["order"] == ready["checks"][ex]["order"]
        assert p["jobs"][k]["rate"] == 5e-5 and p["jobs"][k]["seed"] == seed
    return ready


def archive_cpu():
    ready = preflight(41)
    check_gate()
    folder = Q / "geo"
    target = folder / "STOP"
    if not target.exists():
        with target.open("x") as f:
            json.dump(
                dict(
                    at=now(),
                    reason="GPU preflight verified, transfer to 27",
                    proof=sha(D / "ready-41.json"),
                ),
                f,
            )
    while True:
        running = []
        for p in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                args = p.read_bytes().split(b"\0")
            except (PermissionError, ProcessLookupError, FileNotFoundError):
                continue
            if str(V / "tools/review24/geo24.py").encode() in args:
                running.append(str(p.parent.name))
        if not running:
            break
        time.sleep(3)
    if not CPU.exists():
        shutil.copytree(folder, CPU)
    summary = {}
    for ex in ["E03", "E10"]:
        for path in (folder / ex).rglob("*"):
            if path.is_file():
                assert sha(path) == sha(CPU / path.relative_to(folder))
        d = rd(CPU / ex / "control/progress.json")
        assert not (CPU / ex / "control/verified.json").exists()
        summary[ex] = dict(
            step_last_saved=d["step"], seconds=d["elapsed"], last=d["at"]
        )
        log = Q / ("geo-" + ex + ".log")
        if log.exists() and not (CPU / log.name).exists():
            shutil.copy2(log, CPU)
    dump(D / "cpu-closed.json", dict(time=now(), ready=ready["at"], partial=summary))
    print(now(), "PC prepared, CPU closed", summary, flush=True)


def fetch(k):
    paths = [
        "initial.json",
        "run.json",
        "state.json",
        "result.json",
        "timing22.jsonl",
        "fields.pt",
        "checkpoint.pt",
    ]
    text = (
        "cd CAE-Oracle/review20/geo25/"
        + k
        + "\n"
        + "".join("get " + name + "\n" for name in paths)
    )
    sp.run(
        ["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", HOST],
        cwd=GPU / k,
        input=text,
        text=True,
        check=True,
        timeout=900,
    )


def collect(k):
    work = GPU / k
    p = rd(work / "manifest.json")
    started = rd(work / "started.json")
    assert p["session"] == started["session"]
    if not (work / "verified.json").exists():
        fetch(k)
        assert rd(work / "run.json") == started
        sp.run(
            [
                os.environ["TORCHPY"],
                "-Bu",
                str(D / "verify27.py"),
                str(work),
                str(work / "manifest.json"),
                p["session"],
            ],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                PYTHONPATH=str(V / "tools/review16") + ":" + os.environ["TORCHPATH"],
            ),
            cwd=V,
            check=True,
        )
    r = rd(work / "result.json")
    init = rd(work / "initial.json")
    proof = rd(work / "verified.json")
    assert (
        sha(work / "result.json") == proof["result"]
        and sha(work / "run.json") == proof["config"]
    )
    score = proof["scored"]
    spec = p["jobs"][k]
    exp = p["experiment"]
    assert r["machine"] == "RTX3060" and r["updates"] == 800 and r["spec"] == spec
    assert (
        init["initial"] == exp["initial"]
        and init["order"] == exp["order"]
        and init["precision"] == "fp32"
    )
    radii = exp["scales"]["radii"] if exp["arm"] == "radii" else [0.05, 0.25]
    assert init["radii"] == [[radii[0], 8], [radii[1], 32]]
    ids = [x["id"] for x in r["validation"]]
    refs = baselines(spec["ex"], ids)
    assert all(abs(refs[n] - score[n]) < 1e-7 for n in refs)
    row = dict(
        **spec,
        machine=r["machine"],
        arm=exp["arm"],
        initial=init["initial"],
        order=init["order"],
        cases=",".join(ids),
        case_pct=score["case_pct"],
        case_mm=score["case_mm"],
        **refs,
        seconds=r["seconds"],
        wall_s=r["ended"] - r["started"],
        proof=sha(work / "verified.json"),
        run_id=r["run_id"],
        session=r["session"],
        config=proof["config"],
        source=started["launcher"],
    )
    dump(work / "receipt.json", row)
    return row


def execute(k, seed):
    work = GPU / k
    preflight(seed)
    check_gate()
    p = rd(work / "manifest.json")
    session = p["session"]
    if (work / "verified.json").exists():
        return collect(k)
    assert not any((x / "STOP").exists() for x in (D, work, OUT, O, Q, R))
    status = json.loads(sp.check_output(remote("status", k), timeout=45))
    assert not status["stop"]
    child = None
    if not status["exists"]:
        assert not (work / "authorized.json").exists()
        dump(
            work / "authorized.json",
            dict(
                time=now(),
                owner="pc",
                session=session,
                hash=sha(work / "manifest.json"),
            ),
        )
        with (work / "launch.log").open("xb") as log:
            child = sp.Popen(
                remote("run", k, session),
                stdin=sp.DEVNULL,
                stdout=log,
                stderr=sp.STDOUT,
            )
    else:
        assert rd(work / "authorized.json")["session"] == session
    while True:
        time.sleep(6)
        try:
            status = json.loads(sp.check_output(remote("status", k), timeout=45))
        except (sp.SubprocessError, ValueError):
            continue
        dump(D / "live.json", dict(at=now(), key=k, **status))
        cfg = status.get("job")
        if cfg:
            assert cfg["session"] == session and cfg["manifest"] == sha(
                work / "manifest.json"
            )
            if not (work / "started.json").exists():
                dump(work / "started.json", cfg)
                print(now(), k, "started", cfg["run_id"], flush=True)
            if (
                any((p / "STOP").exists() for p in [D, work, O, R, OUT, Q])
                and not status["stop"]
            ):
                sp.run(remote("stop", k, session), timeout=20, check=True)
        state = status.get("state", {})
        if state.get("stage") == "complete":
            if child and child.poll() is None:
                child.wait(timeout=60)
            return collect(k)
        if child and child.poll() is not None and child.returncode not in (0, 255):
            raise RuntimeError(f"{k} worker {child.returncode}")
        if (
            cfg
            and (not child or child.returncode == 255)
            and time.time() - state.get("at", cfg["started"]) > 240
            and state.get("stage") != "pause"
        ):
            raise RuntimeError("remote ambiguous, no new action")


def order():
    rows = []
    for seed in [41, 42]:
        if seed == 42 and not (D / "ready-42.json").exists():
            if not (GPU / names(42)[0][0]).exists():
                prepare(42)
            validate(42)
        for k, _, _ in names(seed):
            result = execute(k, seed)
            rows.append(result)
            table(D / "validation.csv", rows)
            print(
                now(),
                "verified",
                k,
                result["case_pct"],
                result["zero"],
                result["train_mean"],
                result["matched_mean"],
                flush=True,
            )
        decision = decide(rows)
        dump(
            D / f"decision-{seed}.json",
            dict(at=now(), evidence=sha(D / "validation.csv"), **decision),
        )
        if decision["decision"] != "repeat":
            break
    assert decision["decision"] != "repeat"
    dump(
        D / "decision.json",
        dict(at=now(), evidence=sha(D / "validation.csv"), **decision),
    )
    with locked() as book:
        book["geo27"].update(
            stage="pending_rule" if decision["decision"] == "adopt" else "retained",
            proof=sha(D / "decision.json"),
        )
    print(now(), decision, flush=True)


def run():
    mutex = (O / "pc-single.lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX)
    assert (D / "cpu-closed.json").exists() and (OUT / "first_wave.json").exists()
    prior = rd(LEDGER)["jobs"][JOBS["lite-29M"]["id"]]
    assert (
        prior["stage"] in ("verified", "investigate")
        and sha(O / prior["spec"]["id"] / "verified.json") == prior["score"]["verified"]
    )
    if not (D / "decision.json").exists():
        order()
    spec = JOBS["meshgraphnet_ar"]
    k = spec["id"]
    assert rd(LEDGER)["jobs"][k]["stage"] == "after_geo27"
    set_job(k, "fit")
    score = launch(spec, False)
    set_job(k, "verified" if acceptable(score) else "investigate", score=score)
    dump(D / "e08-complete.json", dict(at=now(), digest=sha(LEDGER)))
    mutex.close()
    from pair25 import main

    assert not (OUT / "pair").exists()
    main()


if __name__ == "__main__":
    assert __debug__
    try:
        if sys.argv[1:] == ["--close-cpu"]:
            archive_cpu()
        elif sys.argv[1:] == ["--after-cpu"]:
            run()
        else:
            raise ValueError("operation")
    except Exception:
        dump(
            D / f"issue-{time.time_ns()}.json",
            dict(at=now(), trace=traceback.format_exc()),
        )
        raise
