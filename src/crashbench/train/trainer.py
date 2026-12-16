"""Train until validation plateaus or a cumulative safety limit is reached."""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import random
from time import perf_counter

import torch

from crashbench.data import CrashDataset, FieldStats
from crashbench.eval.evaluate import evaluate
from crashbench.models.lora import configure_finetune
from crashbench.train.checkpoint import atomic_save, capture_rng, config_hash, load_resume, restore_rng
from crashbench.train.common import build_model, configure_data, load_config, output_root, skip_reason
from .batching import Queries, loader, training_loss
from .engine import batch_size, initialize, learning_rate_factor, settings, update
from .sampling import EpochSampler

logger = logging.getLogger(__name__)


def _datasets(cfg: dict, root: Path, saved: dict | None):
    # Pin sampler indices even if the simulation batch publishes additional rows.
    selection = saved or {}
    if not saved and "counterpart" in cfg:
        manifest = root / cfg["counterpart"] / "run.json"
        if manifest.exists():
            selection = json.loads(manifest.read_text(encoding="utf-8"))
    options = dict(index=cfg["index"], examples=cfg["examples"], data_root=cfg.get("data_root"))
    training = CrashDataset(**options, split="train", limit=cfg.get("limit"), seed=cfg["seed"],
                            include_contact_study=cfg.get("data", {}).get("include_contact_study", False),
                            run_names=selection.get("train_runs"))
    absent = set(cfg["examples"]) - {r.example.split("_")[0] for r in training.runs}
    if absent:
        raise ValueError(f"no training runs for {sorted(absent)}")
    validation = CrashDataset(**options, split="val", run_names=selection.get("val_runs"))
    test = CrashDataset(**options, split="test", run_names=selection.get("test_runs"))
    return training, validation, test


def _model(cfg: dict, stats: FieldStats, root: Path, saved: dict | None):
    model = build_model(cfg, stats)
    if cfg.get("initialize") and not saved:
        path = root / cfg["initialize"] / "model.pt"
        source = torch.load(path, map_location="cpu", weights_only=True)
        if (source["config"]["examples"] != cfg["source"]
                or source["config"]["model"] != cfg["model"]):
            raise ValueError("pretraining checkpoint does not match source and architecture")
        model.load_state_dict(source["model"])
    configure_finetune(model, cfg)
    if saved:
        model.load_state_dict(saved["model"])
    return model


def _log(directory: Path, row: dict) -> None:
    line = json.dumps(row, allow_nan=False)
    logger.info(line)
    with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def train(cfg: dict, device_name: str = "cpu", root: Path | None = None, *,
          resume: str | Path | None = None, resume_force: bool = False,
          gpu_shared: bool = False, standalone_samples_per_second: float | None = None,
          vram_target_gb: float | None = None, calibrated_batch_size: int | None = None) -> dict:
    """Resume at the next unconsumed batch and publish the validation selection last."""
    if reason := skip_reason(cfg):
        logger.warning("Skipping %s. %s", cfg["name"], reason)
        return dict(name=cfg["name"], status="skipped", reason=reason)
    session_start = perf_counter()
    root = output_root(cfg, root)
    cfg = settings(configure_data(cfg, None, None))
    directory = root / cfg["name"]
    digest = config_hash(cfg)
    saved = load_resume(directory, resume, digest, resume_force)
    state = saved or {}
    interval = cfg["checkpoint_every_min"] * 60
    convergence = cfg["stop"] == "convergence"
    max_steps = cfg.get("max_steps")
    budget = cfg["minutes"] * 60 if cfg["stop"] == "time_budget" else None
    target = vram_target_gb or cfg["vram_target_gb"]
    device = initialize(cfg, device_name, target)
    cuda = device.type == "cuda"
    amp = cuda and cfg["amp"]
    sampler_rng = random.Random(cfg["seed"])
    train_data, val_data, test_data = _datasets(cfg, root, saved)
    train_data.cache_ram = cfg["cache"] == "ram"
    stats = FieldStats(**saved["stats"]) if saved else FieldStats.fit(train_data)
    model = _model(cfg, stats, root, saved).to(device).train()
    if cfg["compile"]:
        model.compile()
    stats = stats.to(device)
    queries = Queries(train_data, cfg)
    lengths = [len(train_data.times(i)) for i in range(len(train_data))]
    sampler = EpochSampler.create(lengths, cfg, sampler_rng, state.get("sampler"))
    size = state.get("batch_size") or calibrated_batch_size or batch_size(
        model, queries, stats, cfg, device, target, sampler)
    steps_per_epoch = sampler.steps_per_epoch(size)
    plan = []
    batches = loader(queries, plan, cfg, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    lr = cfg["lr"] * math.sqrt(size)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, steps_per_epoch, cfg))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps, total, elapsed = state.get("steps", 0), state.get("loss_sum", 0.0), state.get("elapsed_s", 0.0)
    samples, epochs = state.get("samples", steps), state.get("epochs", 0)
    epoch_start = state.get("epoch_start_s", 0.0)
    previous_wall = state.get("wall_time_s", 0.0)
    previous_peak = state.get("peak_vram_MiB") or 0.0
    gpu_shared = gpu_shared or state.get("gpu_shared", False)
    standalone = standalone_samples_per_second or state.get("standalone_samples_per_second")
    last_loss = state.get("final_train_loss")
    best = state.get("best")
    reference, stale = state.get("patience_reference"), state.get("stale_validations", 0)
    pending = state.get("pending_validation", False)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if amp and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"], sampler_rng, device)
    directory.mkdir(parents=True, exist_ok=saved is not None)
    del state, saved
    runs = dict(train_runs=[r.name for r in train_data.runs], val_runs=[r.name for r in val_data.runs],
                test_runs=[r.name for r in test_data.runs])
    info = dict(trainable_params=sum(p.numel() for p in trainable), config=cfg, device=str(device),
                params=sum(p.numel() for p in model.parameters()), config_hash=digest, **runs,
                batch_size=size, lr=lr, samples_per_epoch=sampler.size, gpu_shared=gpu_shared,
                standalone_samples_per_second=standalone, vram_target_gb=target,
                gpu_name=torch.cuda.get_device_name(device) if cuda else None)
    manifest = directory / "run.json"
    manifest.write_text(json.dumps(info, indent=2), encoding="utf-8")
    logger.info("Trainable parameters: %d, batch size: %d", info["trainable_params"], size)
    if best:
        atomic_save(best, directory / "best.pt")

    def peak_mib():
        return max(previous_peak, torch.cuda.max_memory_allocated(device) / 2**20) if cuda else None

    def wall_time():
        return previous_wall + (perf_counter() - session_start)

    def stopped_by():
        if convergence:
            if elapsed >= cfg["max_hours"] * 3600:
                return "max_hours"
            if stale >= cfg["patience"]:
                return "early_stopping"
            if epochs >= cfg["max_epochs"]:
                return "max_epochs"
        elif max_steps is not None:
            if steps >= max_steps:
                return "max_steps"
        elif elapsed >= budget:
            return "time_budget"
        return None

    def snapshot():
        return dict(config=cfg, model=model.state_dict(), stats=vars(stats.to("cpu")))

    def checkpoint(*, pending_validation=False):
        # Include the previous selection so even a lone last.pt is portable.
        atomic_save(dict(**snapshot(), **runs, config_hash=digest,
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         scaler=scaler.state_dict(), rng=capture_rng(sampler_rng, device),
                         steps=steps, loss_sum=total, elapsed_s=elapsed, best=best,
                         samples=samples, epochs=epochs, epoch_start_s=epoch_start,
                         sampler=sampler.state_dict(), batch_size=size, wall_time_s=wall_time(),
                         peak_vram_MiB=peak_mib(), gpu_shared=gpu_shared,
                         standalone_samples_per_second=standalone, final_train_loss=last_loss,
                         patience_reference=reference, stale_validations=stale,
                         pending_validation=pending_validation,
                         best_val_loss=best["report"]["loss"] if best else None),
                    directory / "last.pt")

    def validate():
        nonlocal best, reference, stale
        report = evaluate(model, val_data, stats, cfg, device)
        model.train()
        value = report["loss"]
        epoch = epochs + int(sampler.position > 0)
        if best is None or value < best["report"]["loss"]:
            atomic_save(dict(**snapshot(), report=report, step=steps, epoch=epoch, seconds=elapsed),
                        directory / "best.pt")
            # Freeze the selected tensors before the next optimizer update.
            best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        if convergence and not sampler.position:
            if reference is None or value < reference * (1 - cfg["min_delta_rel"]):
                reference, stale = value, 0
            else:
                stale += 1
        _log(directory, dict(step=steps, epoch=epoch, val_loss=value,
                             val_rollout_loss=report.get("rollout_loss"),
                             val_one_step_loss=report.get("one_step_loss"), stale_validations=stale))

    if pending:
        validate()
        checkpoint()
    elif not (directory / "last.pt").exists():
        checkpoint()
    if cuda:
        torch.cuda.synchronize(device)
    next_save = (int(elapsed / interval) + 1) * interval
    while not stopped_by():
        start = perf_counter()
        plan[:] = sampler.batches(size)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = training_loss(model, batch.to(device), stats, cfg)
            step_lr = optimizer.param_groups[0]["lr"]
            last_loss, applied = update(loss, model, optimizer, scaler)
            if applied:
                scheduler.step()
            if cuda:
                torch.cuda.synchronize(device)
            steps += 1
            samples += len(batch)
            total += last_loss * len(batch)
            completed = sampler.consume(len(batch))
            elapsed += perf_counter() - start
            if steps == 1 or steps % cfg["log_every"] == 0:
                _log(directory, dict(step=steps, seconds=elapsed, train_loss=last_loss,
                                     lr=step_lr, peak_vram_MiB=peak_mib(),
                                     samples_per_second=samples / max(elapsed, 1e-12)))
            if completed:
                epochs += 1
                _log(directory, dict(epoch=epochs, epoch_seconds=elapsed - epoch_start,
                                     seconds=elapsed, step=steps, samples=samples))
                epoch_start = elapsed
            due = elapsed >= next_save
            score = (completed and epochs % cfg["val_every_epochs"] == 0) if convergence else due
            if due or score or stopped_by() or steps == 1:
                model.zero_grad(set_to_none=True)
                if val_data and (score or stopped_by()):
                    # A timeout while scoring repeats only the pending validation.
                    checkpoint(pending_validation=True)
                    validate()
                checkpoint()
                next_save = (int(elapsed / interval) + 1) * interval
            if stopped_by():
                break
            start = perf_counter()

    optimizer.state.clear()
    if best:
        model.load_state_dict(best["model"])
        (directory / "val.json").write_text(json.dumps(best["report"], indent=2), encoding="utf-8")
    test = evaluate(model, test_data, stats, cfg, device) if test_data else None
    if test:
        (directory / "test.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    wall = wall_time()
    speed = samples / max(elapsed, 1e-12)
    val_loss = best["report"]["loss"] if best else None
    summary = dict(name=cfg["name"], params=info["params"], budget_s=budget, max_steps=max_steps,
                   max_hours=cfg["max_hours"], converged=stopped_by() == "early_stopping",
                   stopped_by=stopped_by(), epochs=epochs, best_epoch=best.get("epoch") if best else None,
                   seconds=elapsed, time_to_best_s=best.get("seconds") if best else None,
                   steps=steps, samples=samples, batch_size=size, it_s=steps / max(elapsed, 1e-12),
                   wall_time_s=wall, gpu_hours=wall / 3600 if cuda else 0.0, gpu_name=info["gpu_name"],
                   gpu_shared=gpu_shared, peak_vram_MiB=peak_mib(), samples_per_second=speed,
                   standalone_samples_per_second=standalone if gpu_shared else speed,
                   train_loss=total / samples, final_train_loss=last_loss, best_val_loss=val_loss,
                   val_loss=val_loss, val_one_step_loss=best["report"].get("one_step_loss") if best else None,
                   val_rollout_loss=best["report"].get("rollout_loss") if best else None,
                   test_loss=test["loss"] if test else None,
                   val_runs=len(val_data), train_runs=len(train_data), test_runs=len(test_data))
    if test and stats.param_names:
        summary.update(test_relative_l2_displacement=test["overall"]["relative_l2_displacement"],
                       test_qoi_mae=test["overall"]["qoi_mae"], qoi_unit=test["qoi_unit"])
    _log(directory, summary)
    manifest.write_text(json.dumps({**info, **summary, **runs}, indent=2, allow_nan=False), encoding="utf-8")
    atomic_save(snapshot(), directory / "model.pt")
    return summary


def main(argv: list[str] | None = None) -> None:
    """Parse command arguments and execute the selected operation."""
    parser = argparse.ArgumentParser(prog="crashbench train", description=__doc__)
    config = parser.add_mutually_exclusive_group(required=True)
    config.add_argument("profile", type=Path, nargs="?")
    config.add_argument("--config", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--example")
    parser.add_argument("--pair")
    parser.add_argument("--stage", choices=["pretrain", "finetune", "scratch"])
    parser.add_argument("--n", choices=["5", "10", "20", "40", "all"])
    parser.add_argument("--index", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<index>")
    parser.add_argument("--resume", metavar="auto|PATH")
    parser.add_argument("--resume-force", action="store_true")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--max-steps", type=int)
    stop.add_argument("--minutes", type=float)
    stop.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--min-delta", type=float, dest="min_delta_rel")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--batch-size", type=lambda v: v if v == "auto" else int(v))
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--cache", choices=("ram", "none"))
    parser.add_argument("--compile", action="store_true", default=None)
    args = parser.parse_args(argv)
    n = int(args.n) if args.n and args.n.isdigit() else args.n
    cfg = load_config(args.config or args.profile, args.model, args.example, args.pair, args.stage, n)
    if args.name:
        if Path(args.name).name != args.name or args.name in (".", ".."):
            parser.error("--name must be a single directory name")
        cfg["name"] = args.name
    if args.minutes is not None or args.max_epochs is not None:
        cfg.pop("max_steps", None)
        cfg.pop("profile_minutes", None)
        cfg["stop"] = "time_budget" if args.minutes is not None else "convergence"
    for key in ("max_steps", "minutes", "max_epochs", "patience", "min_delta_rel", "max_hours",
                "batch_size", "num_workers", "cache", "compile"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg = configure_data(cfg, args.data_root, args.index)
    train(cfg, args.device, args.output_dir, resume=args.resume, resume_force=args.resume_force)


if __name__ == "__main__":
    main()
