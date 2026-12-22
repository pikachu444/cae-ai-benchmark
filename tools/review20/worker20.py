"""Windows probes: exactly the first 200 updates of an 8000-update run, one process at a time."""

import os
import sys
import time
import math
import statistics
import json
import threading
from pathlib import Path
from stage20 import read, sha, ROOT
import psutil

RULE = read(ROOT / "policy.json")
os.environ.update(
    CUDA_MODULE_LOADING="LAZY",
    # Match the offline Kaggle launcher in src/runtime8.py, including MGN sum_efeat.
    TORCH_COMPILE_DISABLE="1",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
    WANDB_MODE="offline",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    WANDB_DISABLED="true",
)
VENDOR = Path("C:/SourceCodes/CAE-AI-Benchmark/Phase01/v2/P1_E8_15/vendor")


def write(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(p)


class Meter:
    def __init__(self, path):
        self.work = path
        self.process = psutil.Process()
        self.low = False
        self.minimum = 2**64
        self.sample()

    def sample(self):
        free = psutil.virtual_memory().available
        self.minimum = min(self.minimum, free)
        if free < RULE["low_water_bytes"]:
            self.low = True

    def watch(self):
        while True:
            self.sample()
            time.sleep(0.1)

    def reason(self):
        self.sample()
        if (ROOT / "STOP").exists() or (self.work / "STOP").exists():
            return "stop"
        return "pause" if self.low else None

    def report(self, torch):
        mem = self.process.memory_info()
        return dict(
            peak_working_set=mem.peak_wset,
            peak_pagefile=mem.peak_pagefile,
            min_available=self.minimum,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            pid=os.getpid(),
        )


def snapshot(torch, t, step, values, elapsed, path, key):
    torch.cuda.synchronize()
    state = dict(
        model=t.model.state_dict(),
        opts=[o.state_dict() for o in t.opts],
        schedules=[s.state_dict() for s in t.schedules],
        samples=t.samples,
        supervised=t.supervised,
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        order=t.order.getstate(),
        aug=t.aug.getstate(),
        pool=t.pool,
        step=step,
        values=values,
        elapsed=elapsed,
        key=key,
    )
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore(torch, t, path, key):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert state["key"] == key and state["step"] == state["samples"] == len(
        state["values"]
    )
    t.model.load_state_dict(state["model"], strict=True)
    for opt, record in zip(t.opts, state["opts"], strict=True):
        opt.load_state_dict(record)
    for schedule, record in zip(t.schedules, state["schedules"], strict=True):
        schedule.load_state_dict(record)
    t.samples, t.supervised, t.pool = (
        state["samples"],
        state["supervised"],
        state["pool"],
    )
    t.order.setstate(state["order"])
    t.aug.setstate(state["aug"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    return state["step"], state["values"], state["elapsed"]


def run(path, attempt):
    folder = path.parent
    meter = Meter(folder)
    threading.Thread(target=meter.watch, daemon=True).start()
    config = read(path)
    index = config["index"]
    spec = config["spec"]
    assert config["policy"] == sha(ROOT / "policy.json") and config["worker"] == sha(
        Path(__file__)
    )
    assert config["commit"] == RULE["training_commit"]
    assert (
        spec["model"] == RULE["ordered_models"][index]
        and spec["rate"] == RULE["rates"][index]
    )
    assert (
        spec["role"] == "main"
        and spec["updates"] == 8000
        and spec["batch"] == 1
        and spec["seed"] == 41
    )
    assert spec["ex"] == RULE["example"] and config["limit"] == 200
    key = sha(path)
    entry = dict(
        config=key,
        run_id=config["run_id"],
        attempt=attempt,
        model=spec["model"],
        started=time.time(),
    )
    write(folder / "state.json", dict(**entry, stage="imports"))
    sys.path[:0] = [str(ROOT / "package/src"), str(VENDOR)]
    import torch

    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1 and "3060" in torch.cuda.get_device_name()
    assert sys.flags.utf8_mode and config["lazy"] == sha(ROOT / "lazy20.py")
    if spec["model"] in ("meshgraphnet", "transolver"):
        import lazy20

        lazy20.setup()
    import shell16

    assert Path(shell16.__file__).resolve().parent == ROOT / "package/src"
    write(
        folder / "state.json", dict(**entry, stage="initialize", **meter.report(torch))
    )
    # In the Kaggle export, raw Zarr has already become one .pt per design.
    # Keep the original mmap=True case loader. No DataLoader workers, pinning or cache.
    t = shell16.Shell16(ROOT / "cases", spec, "cuda", {})
    split = read(ROOT / (spec["ex"] + ".json"))
    assert all(t.meta[k] == split[k] for k in ("train", "val"))
    cp = folder / "checkpoint.pt"
    step, values, elapsed = restore(torch, t, cp, key) if attempt else (0, [], 0.0)
    entry.update(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        base_step=step,
    )

    def checkpoint(reason):
        snapshot(torch, t, step, values, elapsed, cp, key)
        write(
            folder / "state.json",
            dict(**entry, stage=reason, step=step, cp=sha(cp), **meter.report(torch)),
        )
        raise SystemExit(75 if reason == "pause" else 76)

    torch.cuda.synchronize()
    while step < config["limit"]:
        reason = meter.reason()
        if reason:
            checkpoint(reason)
        start = time.perf_counter()
        value = t.update(step + 1)
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        assert math.isfinite(value)
        values.append(value)
        step += 1
        if step == 1 or step % 10 == 0:
            write(
                folder / "state.json",
                dict(
                    **entry,
                    stage="training",
                    step=step,
                    elapsed=elapsed,
                    **meter.report(torch),
                ),
            )
    reason = meter.reason()
    if reason:
        checkpoint(reason)
    import runner16

    class Interrupt(Exception):
        pass

    def check():
        if meter.reason():
            raise Interrupt

    start = time.perf_counter()
    try:
        validation = runner16.evaluate(t, check, key)
    except Interrupt:
        checkpoint(meter.reason() or "pause")
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    assert [r["id"] for r in validation] == split["val"] and step == t.samples == len(
        values
    ) == 200
    result = dict(
        **entry,
        step=step,
        samples=t.samples,
        supervised_times=t.supervised,
        objective=statistics.mean(values),
        relative_pct=statistics.mean(r["rel_pct"] for r in validation),
        rmse_mm=statistics.mean(r["rmse_mm"] for r in validation),
        values=values,
        seconds=elapsed,
        updates_per_second=step / elapsed,
        validation_s=seconds,
        validation=validation,
        ended=time.time(),
        **meter.report(torch),
    )
    write(folder / "result.json", result)
    write(
        folder / "state.json",
        dict(**entry, stage="done", step=step, **meter.report(torch)),
    )


if __name__ == "__main__":
    assert __debug__
    run(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
