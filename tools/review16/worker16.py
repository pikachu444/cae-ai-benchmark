"""One CUDA device per worker. Fresh optimizer and initialization for every candidate."""

import sys, json, gc
from pathlib import Path
from control7 import Control
from heartbeat9 import permission
from protocol7 import json_sha
from runner16 import train


def write(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(p)


def run():
    msg = json.load(sys.stdin)
    plan = msg["plan"]
    idx = msg["index"]
    where = Path.cwd()
    parent = msg["parent"]
    work = where / ("gpu" + str(idx))
    work.mkdir(exist_ok=False)
    c = Control(work, plan["run_id"], msg["commit"], json_sha(plan), 10, 1)
    c.reader = lambda: permission(where, c.run_id)
    total = 0
    ordinal = 0

    def progress(step, force=False):
        if step % 10 == 0 or force:
            write(where / f"tick{idx}.json", [ordinal, step])
        permission(where, c.run_id)
        if (where / "STOP").exists() or not c.allow(total + step, force=force):
            raise InterruptedError(c.stopped or "parent STOP")

    try:
        progress(0, True)
        import torch

        assert torch.cuda.device_count() == 1 and "T4" in torch.cuda.get_device_name(0)
        torch.set_num_threads(1)
        info = dict(
            worker=c.session,
            session=parent,
            commit=msg["commit"],
            run_id=c.run_id,
            slot=idx,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0),
        )
        write(work / "runtime.json", info)

        for ordinal, spec in enumerate(plan["slots"][idx]):
            progress(0, True)
            assert spec["rate"] in plan["allowed_rates"][spec["model"]]
            assert spec["updates"] == plan["n"] and spec["role"] == plan["stage"]
            result = train(
                Path(msg["data"]),
                spec,
                "cuda",
                progress,
                work,
                plan,
                info,
                msg["policy"],
            )
            write(where / (spec["id"] + ".json"), result)
            c.emit(
                dict(
                    event="done",
                    trial=spec["id"],
                    updates=result["updates"],
                    convergence=result["convergence"],
                )
            )
            total += result["updates"]
            del result
            gc.collect()
            torch.cuda.empty_cache()
        ordinal = len(plan["slots"][idx])
        progress(0, True)
        write(work / "complete.json", dict(**info, updates=total, jobs=ordinal))
    except BaseException as exc:
        write(
            work / "issue.json",
            dict(trial=ordinal, name=type(exc).__name__, message=str(exc)[:320]),
        )
        (where / "STOP").touch()
        raise


if __name__ == "__main__":
    run()
