"""Single Windows GPU owner. Authenticate the manifest before loading data or training."""

import json, sys, time, subprocess, uuid, math, statistics
from pathlib import Path
import psutil
from stage20 import ROOT, read, sha, extract
from worker20 import snapshot, restore, VENDOR
from io22 import LocalMeter as Meter, PC, event, tracked, write as atomic

BASE = ROOT / "main22"
CONFIG = ROOT / "approved22.json"
COMMIT = "969733def997b0dbe980d5315fde6d2a2899848d"
MIB = 2**20


def admits(available, peak):
    # Entry is expressed in decimal GB. Runtime pause and resume use MiB.
    return available - peak >= 500_000_000


def stopped(work):
    return any((p / "STOP").exists() for p in (ROOT, BASE, work))


def inputs(package, ex):
    meta = package["examples"][ex]
    dest = ROOT / "cases"
    group = meta["group"]
    path = ROOT / ("cae10_dynamic.bin" if group == "dynamic" else group + ".bin")
    if not path.is_file():
        raise FileNotFoundError(group)
    mark = BASE / (group + ".verified")
    ident = [path.stat().st_size, path.stat().st_mtime_ns, meta["data"]]
    if not mark.exists() or read(mark) != ident:
        assert sha(path) == ident[-1]
        atomic(mark, ident)
    extract(path, dest, meta["files"])
    assert all(sha(dest / n) == h for n, h in meta["files"].items())
    return dest


def manifest(expected):
    assert sha(CONFIG) == expected
    package = read(CONFIG)
    assert package["commit"] == COMMIT
    assert all(sha(ROOT / n) == h for n, h in package["files"].items())
    return package


def available():
    return psutil.virtual_memory().available


def run(work, attempt, expected):
    write = tracked(work, attempt)
    job = read(work / "run.json")
    package = manifest(expected)
    spec = job["spec"]
    assert job["manifest"] == expected and spec == package["jobs"][spec["id"]]
    assert (
        spec["batch"] == 1
        and spec["seed"] == 41
        and spec["updates"] == 8000
        and spec["role"] == "main"
    )
    assert (
        spec["model"] in ("transolver", "meshgraphnet", "lite-5M")
        and sys.flags.utf8_mode
    )
    key = sha(work / "run.json")
    mem = Meter(work)
    import threading

    threading.Thread(target=mem.watch, daemon=True).start()
    sys.path[:0] = [str(ROOT / "package/src"), str(VENDOR)]
    import torch

    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1 and "3060" in torch.cuda.get_device_name()
    if spec["model"] != "lite-5M":
        import lazy20

        lazy20.setup()
    import runner16
    from protocol7 import Progress

    assert Path(runner16.__file__).parent == ROOT / "package/src"
    meta = package["examples"][spec["ex"]]
    trial = runner16.materialize(
        ROOT / "cases", spec, "cuda", {"geometry": meta["geometry"]}
    )
    assert all(trial.meta[k] == meta[k] for k in ("train", "val"))
    step = 0
    values = []
    elapsed = validation_s = 0.0
    trace = []
    best = package["patience"]
    assert best["check_every"] == 200 and not best["stop"]
    progress = Progress(
        **{k: best[k] for k in ("warmup", "window", "threshold_fraction")}
    )
    if attempt:
        saved = read(work / "state.json")
        cp = work / saved["checkpoint"]
        assert (
            sha(cp) == saved["digest"]
            and saved["stage"] == "pause"
            and saved["config"] == key
        )
        step, values, elapsed = restore(torch, trial, cp, key)
        trace = saved["trace"]
        validation_s = saved["validation_s"]
        for v in trace:
            progress.observe(v["step"], v["relative_pct"])
    info = dict(
        machine=PC,
        run_id=job["run_id"],
        session=job["session"],
        spec=spec,
        config_sha256=key,
        commit=COMMIT,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        started=job["started"],
        attempt=attempt,
    )

    def record(stage, **extra):
        write(
            work / "state.json",
            dict(
                config=key,
                run_id=job["run_id"],
                step=step,
                stage=stage,
                at=time.time(),
                elapsed=elapsed,
                validation_s=validation_s,
                trace=trace,
                **mem.report(torch),
                **extra,
            ),
        )

    def reason():
        return "stop" if stopped(work) else mem.reason()

    def save(stage):
        cp = work / f"resume-{attempt}.pt"
        snapshot(torch, trial, step, values, elapsed, cp, key)
        record(stage, checkpoint=cp.name, digest=sha(cp))

    class Break(Exception):
        pass

    def guard():
        if reason():
            raise Break()

    torch.cuda.synchronize()
    record("ready")
    while len(trace) < 40:
        if reason():
            save(reason() or "pause")
            return 75 if read(work / "state.json")["stage"] == "pause" else 76
        if step < (len(trace) + 1) * 200:
            begin = time.perf_counter()
            value = trial.update(step + 1)
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - begin
            assert math.isfinite(value)
            step += 1
            values.append(value)
            if step == 1 or step % 10 == 0:
                record("training")
            continue
        start = time.perf_counter()
        try:
            val = runner16.evaluate(
                trial, guard, key, work / "fields.pt" if step == 8000 else None
            )
            torch.cuda.synchronize()
        except Break:
            save(reason() or "pause")
            return 75 if read(work / "state.json")["stage"] == "pause" else 76
        seconds = time.perf_counter() - start
        validation_s += seconds
        score = statistics.mean(x["rel_pct"] for x in val)
        rmse = statistics.mean(x["rmse_mm"] for x in val)
        progress.observe(step, score)
        trace.append(
            dict(
                step=step,
                objective=statistics.mean(values[-200:]),
                relative_pct=score,
                rmse_mm=rmse,
                samples=trial.samples,
                supervised_times=trial.supervised,
                validation_s=seconds,
                stale=progress.stale,
                lr=[float(o.param_groups[0]["lr"]) for o in trial.opts],
            )
        )
        record("validated")
        if step < 8000 and step % 400 == 0:
            save("rolling")
    assert step == trial.samples == 8000 and len(trace) == 40
    target = work / "checkpoint.pt"
    tmp = work / "final.tmp"
    torch.save(
        dict(
            **info,
            state=trial.model.state_dict(),
            updates=step,
            samples=trial.samples,
            supervised_times=trial.supervised,
            trace=trace,
        ),
        tmp,
    )
    tmp.replace(target)
    result = dict(
        **info,
        updates=step,
        samples=trial.samples,
        supervised_times=trial.supervised,
        trace=trace,
        validation=val,
        relative_pct=score,
        rmse_mm=rmse,
        node_rmse_mm=math.sqrt(
            sum(x["sse_mm2"] for x in val) / sum(x["components"] for x in val)
        ),
        convergence=progress.status(),
        best_step=progress.best_step,
        stale=progress.stale,
        stopped="fixed_N",
        ended=time.time(),
        validation_s=validation_s,
        seconds=elapsed,
        peak_mib=torch.cuda.max_memory_allocated() / MIB,
        final_validation_ms_per_case=seconds * 1000 / len(val),
        fields_sha256=sha(work / "fields.pt"),
        checkpoint_sha256=sha(target),
    )
    write(work / "result.json", result)
    record("complete", result_sha256=sha(work / "result.json"))
    return 0


def supervisor(package, expected, ident, session):
    import msvcrt

    spec = package["jobs"][ident]
    peak = package["peak"][spec["model"]]
    work = BASE / ident
    with (ROOT / "worker.lock").open("a+b") as mutex:
        msvcrt.locking(mutex.fileno(), msvcrt.LK_NBLCK, 1)
        assert not work.exists()
        inputs(package, spec["ex"])
        attempt = 0
        while True:
            if stopped(work):
                return 76
            free = available()
            if free < 768 * MIB if attempt else not admits(free, peak):
                if not attempt:
                    print(json.dumps(dict(started=False, available=free)), flush=True)
                    return 73
                time.sleep(4)
                continue
            if not attempt:
                work.mkdir()
                cfg = dict(
                    machine=PC,
                    started=time.time(),
                    available=free,
                    peak=peak,
                    margin=free - peak,
                    spec=spec,
                    manifest=expected,
                    commit=COMMIT,
                    session=session,
                    run_id=str(uuid.uuid4()),
                    launcher=package["launcher"],
                )
                atomic(work / "run.json", cfg)
                print(json.dumps(cfg), flush=True)
            with (work / f"worker-{attempt}.log").open("xb") as log:
                event(work, "launch", attempt=attempt, available=free)
                code = subprocess.run(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-Bu",
                        str(ROOT / "node22.py"),
                        "worker",
                        expected,
                        ident,
                        str(attempt),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                ).returncode
            if code != 75:
                return code
            assert read(work / "state.json")["stage"] == "pause"
            attempt += 1


def main():
    cmd, expected, *args = sys.argv[1:]
    package = manifest(expected)
    BASE.mkdir(exist_ok=True)
    if cmd == "prepare":
        for ex in args:
            inputs(package, ex)
        print("prepared", args)
    elif cmd == "run":
        return supervisor(package, expected, *args)
    elif cmd == "worker":
        return run(BASE / args[0], int(args[1]), expected)
    elif cmd == "status":
        work = BASE / args[0]
        result = dict(free=available(), stop=stopped(work), exists=work.exists())
        if (work / "run.json").exists():
            result["job"] = read(work / "run.json")
        if (work / "state.json").exists():
            state = read(work / "state.json")
            state["last_validation"] = state.pop("trace")[-1:]
            result["state"] = state
        log = work / "timing22.jsonl"
        if log.exists():
            result["events"] = [
                json.loads(row)
                for row in log.read_text().splitlines()
                if row.endswith("}")
            ]
        print(json.dumps(result))
    elif cmd == "stop":
        work = BASE / args[0]
        assert read(work / "run.json")["session"] == args[1]
        (work / "STOP").touch()
    else:
        raise ValueError(cmd)


if __name__ == "__main__":
    assert __debug__
    raise SystemExit(main())
