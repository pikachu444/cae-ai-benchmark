"""Single NVIDIA laptop worker around the unchanged train-v2-main runner."""

import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import threading
import psutil

ROOT = Path(__file__).resolve().parent
LIMIT = 3 * 2**30


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ram():
    return psutil.virtual_memory().available


def snapshot(trial, info, step, spec, plan, path, reason):
    """Capture completed optimizer updates at a cooperative stop, including RNG and order."""
    import torch
    from protocol7 import json_sha

    data = dict(
        **info,
        spec=spec,
        updates=step,
        samples=trial.samples,
        supervised_times=trial.supervised,
        config_sha256=json_sha([plan, spec]),
        state=trial.model.state_dict(),
        pool=trial.pool,
        order=trial.order.getstate(),
        augmentation=trial.aug.getstate(),
        optimizers=[o.state_dict() for o in trial.opts],
        schedulers=[s.state_dict() for s in trial.schedules],
        cpu_rng=torch.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state(),
        stopped=reason,
        saved=time.time(),
    )
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def run(index, expected):
    manifest = ROOT / "manifest.json"
    assert sha(manifest) == expected and sys.platform == "win32" and __debug__
    msg = json.loads(manifest.read_bytes())
    plan, policy = msg["plan"], msg["policy"]
    for name, digest in msg["sources"].items():
        assert sha(ROOT / name) == digest, name
    spec = plan["jobs"][index]
    assert spec["ex"] == "E8" and spec["rate"] == plan["rates"][spec["model"]]
    assert plan["tag"] == "2f800bc07b39c3ad4a6424692225a6a0e5752fc6"
    assert ram() >= LIMIT and not (ROOT / "STOP").exists()
    sys.path[:0] = [str(ROOT / "app/src"), str(ROOT / "vendor")]
    from control7 import Control
    from protocol7 import require_authorized, json_sha
    from heartbeat9 import permission
    from worker9 import write

    require_authorized(policy, spec["model"], "main", kaggle=False)
    work = ROOT / spec["id"]
    work.mkdir(exist_ok=False)
    c = Control(work, plan["run_id"], plan["tag"], json_sha(plan), 10, 1)
    c.reader = lambda: permission(ROOT, c.run_id, limit=3)
    session = msg["session"]
    low = threading.Event()

    def monitor():
        while not low.wait(0.25):
            if ram() < LIMIT:
                low.set()

    threading.Thread(target=monitor, daemon=True).start()
    holder = []
    try:
        assert c.allow(0, force=True)
        import torch, runner10

        torch.set_num_threads(1)
        assert torch.cuda.device_count() == 1 and "3060" in torch.cuda.get_device_name(
            0
        )
        info = dict(
            worker=c.session,
            session=session,
            commit=plan["tag"],
            run_id=c.run_id,
            slot=0,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0),
        )
        write(work / "runtime.json", info)
        factory = runner10.materialize

        def capture(*args):
            trial = factory(*args)
            holder.append(trial)
            return trial

        runner10.materialize = capture

        def progress(step):
            available = ram()
            if step % 10 == 0:
                write(
                    ROOT / "tick.json",
                    dict(id=spec["id"], step=step, available=available, at=time.time()),
                )
            reason = None
            if low.is_set() or available < LIMIT:
                reason = "RAM_below_3_GiB"
            elif (ROOT / "STOP").exists() or not c.allow(step):
                reason = c.stopped or "operator_stop"
            if reason:
                c.stop(reason, step)
                if holder:
                    snapshot(
                        holder[0], info, step, spec, plan, work / "pause.pt", reason
                    )
                raise InterruptedError(reason)

        gc.collect()
        ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1))
        progress(0)
        result = runner10.train(
            ROOT / "inputs", spec, "cuda", progress, work, plan, info, policy
        )
        write(ROOT / (spec["id"] + ".json"), result)
        c.emit(
            dict(
                event="done",
                trial=spec["id"],
                updates=result["updates"],
                convergence=result["convergence"],
            )
        )
        if low.is_set() or ram() < LIMIT:
            (ROOT / "STOP").touch()
    except BaseException as exc:
        (ROOT / "STOP").touch()
        write(
            work / "issue.json",
            dict(
                error=type(exc).__name__,
                message=str(exc)[:400],
                pause=sha(work / "pause.pt") if (work / "pause.pt").exists() else None,
            ),
        )
        raise


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
