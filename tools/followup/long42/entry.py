"""Update-count test on the notebook: the main training code with another number of updates.

    long39.py start ID    hold the notebook seats, run ID to its end, restart after a memory pause
    long39.py child ID N  one training process
    long39.py status ID   print progress as JSON, read only

Own folder (review20/long39). Same data, split, model, rate, seed, batch and scoring as the main
runs. The rate schedule spans the new number of updates. No test design is read.
"""

import json
import math
import random
import statistics
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path

from dataset import jobs, BASE, scope, folder, old, ROOT as NOTEBOOK
sys.path.insert(0,str(NOTEBOOK))
import batch38 as worker
import psutil
from io22 import PC, event, tracked, write
from memory25 import Telemetry, Watermark
from stage20 import ROOT, read, sha
from worker20 import VENDOR, restore, snapshot

active_job=next(j for j in jobs() if j["id"]==sys.argv[2])
assert active_job["id"] not in old
OUT=scope(active_job)
assert sha(OUT/"plan.json")==active_job["plan"] and sha(OUT/"application.json")==active_job["manifest"]
assert sha(Path(__file__))==active_job["entry"]
assert sha(ROOT/"long39.py")==active_job["runner"]
LOCKS = [ROOT / "worker.lock", *[ROOT / "control26" / f"seat-{i}.lock" for i in range(2)]]


class Busy(Exception):
    pass


@contextmanager
def mutex(path):
    import msvcrt

    with path.open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as ex:
            raise Busy(path.name) from ex
        yield


def careful(path):
    """The writer replaces the file while we read. Try again instead of failing."""
    for i in range(40):
        try:
            return read(path)
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.05)
    return None


def plan():
    p = read(OUT / "plan.json")
    app = read(OUT / "application.json")
    assert sha(OUT / "application.json") == p["application"] and app["commit"] == worker.COMMIT
    assert all(sha(ROOT / n) == h for n, h in app["files"].items())
    return p, app


def stopped(work):
    return any((p / "STOP").exists() for p in (BASE, ROOT, ROOT / "control26", OUT, work))


def child(key, attempt):
    p, app = plan()
    job = p["jobs"][key]
    spec, N = job["spec"], job["updates"]
    assert spec == app["jobs"][spec["id"]] and N in (8000, 24000) and N % 400 == 0
    work = OUT / key
    config = sha(work / "run.json")
    put = tracked(work, attempt)
    mem = Telemetry(work)
    import threading

    threading.Thread(target=mem.watch, daemon=True).start()
    sys.path[:0] = [str(ROOT / "package/src"), str(VENDOR)]
    import torch

    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1 and "3060" in torch.cuda.get_device_name()
    if not spec["model"].startswith("lite-"):
        import lazy20

        lazy20.setup()
    import runner16
    if spec["model"]=="meshgraphnet_ar":
        import adapt19
        runner16.materialize=adapt19.factory(runner16.materialize)
    from method29 import bind
    from protocol7 import Progress

    assert Path(runner16.__file__).parent == ROOT / "package/src"
    meta = app["examples"][spec["ex"]]
    trial = runner16.materialize(ROOT / "cases", spec, "cuda", {"geometry": meta["geometry"]})
    assert all(trial.meta[k] == meta[k] for k in ("train", "val"))
    bind(trial, spec, app, meta)
    if spec["id"].startswith("eq38-"):
        from unit38 import apply

        apply(trial, spec, app, meta)
    if spec["model"]=="geotransolver":
        from unit36 import set_unit
        profile=app["target36"][spec["ex"]]
        assert spec["id"].startswith("rms36-")
        assert meta["files"][spec["ex"]+".pt"]==profile["data"]
        assert profile["train_ids"]==meta["train"]
        set_unit(trial.model.net,profile["scale"])
    # The only change of the training itself.
    assert trial.total == 8000 and trial.samples == 0
    trial.total = N
    for s in trial.schedules:
        assert s.T_max == 8000 and s.last_epoch == 0
        s.T_max = N
    val, train = trial.meta["val"], trial.meta["train"]
    probe = sorted(random.Random(39).sample(train, len(val)))
    assert not set(probe) & set(val)

    best = app["patience"]
    progress = Progress(**{k: best[k] for k in ("warmup", "window", "threshold_fraction")})
    step, values, elapsed, checking, trace = 0, [], 0.0, 0.0, []
    journal = work / "resume.json"
    if journal.exists():
        saved = read(journal)
        cp = work / saved["checkpoint"]
        assert sha(cp) == saved["digest"] and saved["config"] == config
        step, values, elapsed = restore(torch, trial, cp, config)
        trace, checking = saved["trace"], saved["validation_s"]
        for v in trace:
            progress.observe(v["step"], v["relative_pct"])

    def record(stage, **extra):
        put(
            work / "state.json",
            dict(id=key, config=config, step=step, updates=N, stage=stage, at=time.time(),
                 elapsed=elapsed, validation_s=checking, trace=trace, **mem.report(torch), **extra),
        )

    def reason():
        return "stop" if stopped(work) else mem.reason()

    def save(stage):
        previous = read(journal)["checkpoint"] if journal.exists() else ""
        cp = work / ("state-b.pt" if previous == "state-a.pt" else "state-a.pt")
        snapshot(torch, trial, step, values, elapsed, cp, config)
        info = dict(checkpoint=cp.name, digest=sha(cp))
        record(stage, **info)
        write(journal, dict(info, config=config, trace=trace, validation_s=checking, step=step))

    class Break(Exception):
        pass

    def guard():
        if reason():
            raise Break

    def leave():
        r = reason() or "pause"
        save(r)
        return 75 if r == "pause" else 76

    def score(ids, path=None):
        trial.meta["val"] = ids
        try:
            return runner16.evaluate(trial, guard, config, path)
        finally:
            trial.meta["val"] = val

    mean = lambda rows, k: statistics.mean(r[k] for r in rows)  # noqa: E731
    torch.cuda.synchronize()
    record("ready")
    while len(trace) < N // 200:
        if reason():
            return leave()
        if step < (len(trace) + 1) * 200:
            begin = time.perf_counter()
            value = trial.update(step + 1)
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - begin
            assert math.isfinite(value)
            step += 1
            values.append(value)
            if step % 20 == 0:
                record("training")
            continue
        begin = time.perf_counter()
        try:
            checked = score(val, work / "fields.pt" if step == N else None)
            seen = score(probe)
            torch.cuda.synchronize()
        except Break:
            return leave()
        checking += time.perf_counter() - begin
        progress.observe(step, mean(checked, "rel_pct"))
        trace.append(
            dict(step=step, objective=statistics.mean(values[-200:]),
                 relative_pct=mean(checked, "rel_pct"), rmse_mm=mean(checked, "rmse_mm"),
                 train_pct=mean(seen, "rel_pct"), train_mm=mean(seen, "rmse_mm"),
                 elapsed=elapsed, lr=[float(o.param_groups[0]["lr"]) for o in trial.opts])
        )
        record("validated")
        if step < N and step % 400 == 0:
            save("rolling")
    assert step == trial.samples == N
    tmp = work / "final.tmp"
    torch.save(dict(id=key, spec=spec, updates=N, state=trial.model.state_dict()), tmp)
    tmp.replace(work / "checkpoint.pt")
    write(
        work / "result.json",
        dict(id=key, spec=spec, updates=N, machine=PC, commit=worker.COMMIT, config_sha256=config,
             relative_pct=mean(checked, "rel_pct"), rmse_mm=mean(checked, "rmse_mm"),
             train_probe=probe, train_pct=mean(seen, "rel_pct"), train_mm=mean(seen, "rmse_mm"),
             validation=checked, train_validation=seen, trace=trace, seconds=elapsed,
             validation_s=checking, convergence=progress.status(), best_step=progress.best_step,
             started=read(work / "run.json")["started"], ended=time.time(),
             peak_mib=torch.cuda.max_memory_allocated() / 2**20,
             fields_sha256=sha(work / "fields.pt"), checkpoint_sha256=sha(work / "checkpoint.pt")),
    )
    record("complete")
    return 0


def start(key):
    p, app = plan()
    job = p["jobs"][key]
    work = OUT / key
    with ExitStack() as held:
        for path in LOCKS:
            held.enter_context(mutex(path))
        worker.inputs(app, job["spec"]["ex"])
        work.mkdir(exist_ok=True)
        if not (work / "run.json").exists():
            write(work / "run.json", dict(job, plan=sha(OUT / "plan.json"), started=time.time()))
        while not (work / "result.json").exists():
            if stopped(work):
                return 76
            n = len(list(work.glob("worker-*.log")))
            assert n < 60, "too many restarts"
            with (work / f"worker-{n}.log").open("xb") as log:
                code = subprocess.Popen(
                    [sys.executable, "-X", "utf8", "-Bu", str(Path(__file__).resolve()),
                     "child", key, str(n)],
                    stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                ).wait()
            if code == 75:
                while not Watermark.recovered(worker.available()) and not stopped(work):
                    time.sleep(5)
            elif code:
                if code != 76:
                    write(work / "fault.json", dict(code=code, attempt=n, at=time.time()))
                return code
    return 0


def status(key):
    work = OUT / key
    active = False
    try:
        with ExitStack() as held:
            for path in LOCKS:
                held.enter_context(mutex(path))
    except Busy:
        active = True
    s = careful(work / "state.json") if (work / "state.json").exists() else {}
    s = s or {}
    print(json.dumps(dict(
        active=active, done=(work / "result.json").exists(), fault=(work / "fault.json").exists(),
        exists=work.exists(), stage=s.get("stage"), step=s.get("step"), at=s.get("at"),
        elapsed=s.get("elapsed"), validation_s=s.get("validation_s"), last=(s.get("trace") or [None])[-1],
        free=psutil.virtual_memory().available)))


if __name__ == "__main__":
    assert __debug__
    action, key, *rest = sys.argv[1:]
    try:
        if action == "child":
            raise SystemExit(child(key, int(rest[0])))
        if action == "start":
            raise SystemExit(start(key))
        assert action == "status"
        status(key)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1) from None
