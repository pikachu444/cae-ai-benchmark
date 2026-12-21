"""Uniform N and final checkpoint. Validation patience is diagnostic only."""

import hashlib, math, statistics, time, torch
from protocol7 import Progress, json_sha
from worker9 import write


from metric15 import metric


def materialize(root, spec, device, plan):
    if spec["track"] in ("p1_dynamic", "p2_collision"):
        from shell16 import Shell16

        return Shell16(root, spec, device, plan["geometry"])
    from solid16 import Solid16

    return Solid16(root, spec, device)


@torch.inference_mode()
def evaluate(trial, check, config, path=None):
    trial.model.eval()
    validation = []
    output = {}
    for rid in trial.meta["val"]:
        check()
        pred, truth, mask = trial.field(rid, check)
        stats = metric(pred, truth, mask)
        validation.append(
            dict(id=rid, frames=len(truth), rel_pct=stats.pop("relative_pct"), **stats)
        )
        if path:
            output[rid] = dict(
                id=rid,
                mask=hashlib.sha256(mask.numpy().tobytes()).hexdigest(),
                config=config,
                ticks=[0]
                if trial.ex in ("E8", "E9", "09")
                else list(range(2, len(pred) * 2 + 1, 2)),
                u_mm=pred.clone().contiguous(),
            )
    if path:
        torch.save(output, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    return validation


def train(root, spec, device, progress, work, plan, info, policy):
    N = spec["updates"]
    assert (N, spec["role"]) in ((800, "pilot"), (8000, "main"))
    assert N == plan["n"] and spec["batch"] == 1 and spec["seed"] == 41
    fields = work.parent / (spec["id"] + ".fields.pt")
    started = time.time()
    config = json_sha([plan, spec])
    identity = dict(**info, spec=spec, config_sha256=config, started=started)
    trial = materialize(root, spec, device, plan)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    settings = policy["patience"]
    interval = settings["check_every"] if N == 8000 else N
    assert not settings["stop"] and N % interval == 0
    meter = Progress(
        **{k: settings[k] for k in ("warmup", "window", "threshold_fraction")}
    )
    trace = []
    all_loss = []
    train_s = validation_s = io_s = 0.0
    start = time.perf_counter()
    for step in range(1, N + 1):
        progress(step - 1)
        x = trial.update(step)
        if not math.isfinite(x):
            raise ArithmeticError(f"nonfinite objective at {step}")
        all_loss.append(x)
        if step % interval:
            continue
        torch.cuda.synchronize()
        train_s += time.perf_counter() - start
        progress(step)
        start = time.perf_counter()
        val = evaluate(
            trial, lambda: progress(step), config, fields if step == N else None
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        validation_s += elapsed
        if not val or [v["id"] for v in val] != trial.meta["val"]:
            raise ValueError("wrong validation set")
        score = statistics.mean(r["rel_pct"] for r in val)
        rmse = statistics.mean(r["rmse_mm"] for r in val)
        meter.observe(step, score)
        trace.append(
            dict(
                step=step,
                objective=statistics.mean(all_loss[-interval:]),
                relative_pct=score,
                rmse_mm=rmse,
                samples=trial.samples,
                supervised_times=trial.supervised,
                validation_s=elapsed,
                stale=meter.stale,
                lr=[float(o.param_groups[0]["lr"]) for o in trial.opts],
            )
        )
        write(work / "validation.json", dict(id=spec["id"], trace=trace))
        start = time.perf_counter()
        if step == N or step % 400 == 0:
            checkpoint = dict(
                **identity,
                updates=step,
                state=trial.model.state_dict(),
                samples=trial.samples,
                supervised_times=trial.supervised,
                trace=trace,
            )
            if step < N:
                checkpoint.update(
                    optimizers=[o.state_dict() for o in trial.opts],
                    schedulers=[o.state_dict() for o in trial.schedules],
                    order=trial.order.getstate(),
                    augmentation=trial.aug.getstate(),
                    pool=trial.pool,
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                )
            tmp = work / "checkpoint.tmp"
            torch.save(checkpoint, tmp)
            path = (
                work.parent / (spec["id"] + ".pt") if step == N else work / "rolling.pt"
            )
            tmp.replace(path)
        io_s += time.perf_counter() - start
        start = time.perf_counter()
    assert trial.samples == N and trace[-1]["step"] == N
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with fields.open("rb") as f:
        field_hash = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        fields_sha256=field_hash,
        **identity,
        ended=time.time(),
        updates=N,
        samples=trial.samples,
        supervised_times=trial.supervised,
        stopped="fixed_N",
        convergence=meter.status(),
        best_step=meter.best_step,
        stale=meter.stale,
        checkpoint_sha256=digest,
        trace=trace,
        validation=val,
        relative_pct=score,
        rmse_mm=rmse,
        node_rmse_mm=math.sqrt(
            sum(r["sse_mm2"] for r in val) / sum(r["components"] for r in val)
        ),
        seconds=train_s,
        validation_s=validation_s,
        save_s=io_s,
        final_validation_ms_per_case=elapsed * 1000 / len(val),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
