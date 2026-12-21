"""One CUDA device per worker. Fresh optimizer and initialization for every candidate."""

import os, sys, json, time, hashlib, gc, traceback
from pathlib import Path
from control7 import Control
from heartbeat9 import permission
from protocol7 import json_sha
from plan9 import choose, control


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
        from pilot9 import pilot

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

        def run_one(spec):
            nonlocal total
            assert spec["updates"] == 800 and spec["batch"] == 1 and spec["seed"] == 41
            progress(0, True)
            start = time.time()

            def checkpoint(trial, step, history):
                temp = work / "last.tmp"
                torch.save(
                    dict(
                        spec=spec,
                        config_sha256=json_sha([plan, spec]),
                        commit=msg["commit"],
                        state=trial.model.state_dict(),
                        updates=step,
                        losses=history,
                        session=parent,
                        optimizers=[o.state_dict() for o in trial.opts]
                        if step < 800
                        else [],
                        schedulers=[s.state_dict() for s in trial.schedules]
                        if step < 800
                        else [],
                        order=trial.order.getstate(),
                        pool=trial.pool,
                        augmentation=trial.aug.getstate(),
                        rng=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state(),
                    ),
                    temp,
                )
                temp.replace(work / "last.pt")

            result = pilot(Path(msg["data"]), spec, "cuda", progress, checkpoint)
            result.update(
                **info,
                started=start,
                ended=time.time(),
                config_sha256=json_sha([plan, spec]),
            )
            write(where / (spec["id"] + ".json"), result)
            c.emit(
                dict(
                    event="done",
                    trial=spec["id"],
                    updates=result["updates"],
                    relative_pct=result["relative_pct"],
                )
            )
            total += 800
            gc.collect()
            torch.cuda.empty_cache()

        jobs = plan["slots"][idx]
        assert plan["offset"] == 3
        for ordinal, spec in enumerate(jobs[3:], start=3):
            run_one(spec)
        ordinal = len(jobs)
        progress(0, True)
        if idx == 0:
            all_paths = [
                where / (s["id"] + ".json") for slot in plan["slots"] for s in slot[3:]
            ]
            while not all(p.is_file() for p in all_paths):
                progress(0)
                time.sleep(1)
            scores = choose(
                dict(msg["policy"], audit_complete=["figconvunet"]),
                [json.loads(p.read_text()) for p in all_paths],
            )
            write(where / "selection.json", scores)
            run_one(control(scores))
        ordinal += 1
        progress(0, True)
        write(work / "complete.json", dict(**info, updates=total))
    except BaseException as exc:
        write(
            work / "issue.json",
            dict(trial=ordinal, name=type(exc).__name__, message=str(exc)[:320]),
        )
        (where / "STOP").touch()
        raise


if __name__ == "__main__":
    run()
