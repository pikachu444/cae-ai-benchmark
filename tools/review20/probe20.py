"""Single-process admission and checkpointed low-RAM pause. Never signal any other process."""

import subprocess, sys, time, uuid
import psutil
from stage20 import ROOT, read, sha
from worker20 import RULE, write


def wait(folder):
    while True:
        if (ROOT / "STOP").exists() or (folder / "STOP").exists():
            raise SystemExit(76)
        if psutil.virtual_memory().available >= RULE["resume_bytes"]:
            return
        time.sleep(3)


def collect(proc):
    # Poll the process tree as well because Windows venv launches a tiny shim.
    peak = page = combined = 0
    p = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            mem = [child.memory_info() for child in [p, *p.children(recursive=True)]]
            peak = max(peak, max(x.peak_wset for x in mem))
            page = max(page, max(x.peak_pagefile for x in mem))
            combined = max(combined, sum(x.rss for x in mem))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        time.sleep(0.1)
    return dict(
        peak_working_set=peak,
        peak_pagefile=page,
        concurrent_rss=combined,
        returncode=proc.returncode,
    )


def measure(index, revision):
    model = RULE["ordered_models"][index]
    path = ROOT / model
    if index:
        prior = ROOT / RULE["ordered_models"][index - 1]
        assert read(prior / "verified.json")["result"] == sha(prior / "result.json")
    wait(path)
    path.mkdir(exist_ok=False)
    spec = dict(
        track="p1_dynamic",
        ex=RULE["example"],
        model=model,
        id=f"r16-p1_dynamic-{model}-E08-s41",
        role="main",
        updates=8000,
        batch=1,
        seed=41,
        rate=RULE["rates"][index],
    )
    config = dict(
        index=index,
        run_id=str(uuid.uuid4()),
        commit=RULE["training_commit"],
        launcher=revision,
        purpose="resource_probe_only",
        spec=spec,
        limit=200,
        policy=sha(ROOT / "policy.json"),
        lazy=sha(ROOT / "lazy20.py"),
        worker=sha(ROOT / "worker20.py"),
        controller=sha(ROOT / "probe20.py"),
        prepared=sha(ROOT / "E08.ready.json"),
    )
    write(path / "run.json", config)
    parts = []
    while True:
        wait(path)
        with (path / f"log-{len(parts)}.txt").open("xb") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-Bu",
                    str(ROOT / "worker20.py"),
                    str(path / "run.json"),
                    str(len(parts)),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            stats = collect(proc)
        state = read(path / "state.json")
        for k in ("peak_working_set", "peak_pagefile"):
            stats[k] = max(stats[k], state.get(k, 0))
        stats.update(stage=state["stage"], step=state.get("step", 0))
        parts.append(stats)
        write(path / "attempts.json", parts)
        print(model, stats, flush=True)
        if proc.returncode == 75:
            assert (
                state["stage"] == "pause" and sha(path / "checkpoint.pt") == state["cp"]
            )
            continue
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
        break
    result = read(path / "result.json")
    assert result["step"] == result["samples"] == 200 and result["config"] == sha(
        path / "run.json"
    )
    write(
        path / "verified.json",
        dict(
            at=time.time(),
            result=sha(path / "result.json"),
            attempts=sha(path / "attempts.json"),
            config=sha(path / "run.json"),
        ),
    )


if __name__ == "__main__":
    import msvcrt

    assert __debug__ and len(sys.argv) == 3
    idx = int(sys.argv[1])
    rev = sys.argv[2]
    assert idx in (0, 1, 2) and len(rev) == 40 and int(rev, 16)
    assert read(ROOT / "E08.ready.json")["policy"] == sha(ROOT / "policy.json")
    with (ROOT / "worker.lock").open("a+b") as mutex:
        msvcrt.locking(mutex.fileno(), msvcrt.LK_NBLCK, 1)
        measure(idx, rev)
