"""Train one mesh per optimizer step, with a cumulative time or step budget."""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from crashbench.data import CrashDataset, FieldStats
from crashbench.eval.evaluate import evaluate
from crashbench.models.lora import configure_finetune
from crashbench.train.checkpoint import atomic_save, capture_rng, config_hash, load_resume, restore_rng
from crashbench.train.common import (
    build_model, configure_data, load_config, output_root, rollout_loss, select_device, weighted_mse,
)

logger = logging.getLogger(__name__)


def training_loss(
    model: torch.nn.Module, data: CrashDataset, i: int, stats: FieldStats, cfg: dict, device:
    torch.device | str, rng: random.Random
) -> torch.Tensor:
    """Sample a time query or a differentiable autoregressive window."""
    frames = len(data.times(i))
    if cfg["model"] == "meshgraphnet_ar":
        steps = min(cfg["rollout_steps"], frames - 1)
        start = rng.randrange(frames - steps)
        window = data.sample(i, slice(max(0, start - 1), start + steps + 1)).to(device)
        return rollout_loss(model, window, stats, cfg["weights"], first_frame=start == 0)
    sample = data.sample(i, rng.randrange(1, frames)).to(device)
    out = model(sample.mesh, sample.params, sample.time)
    return weighted_mse(out, stats.normalize(sample.targets), cfg["weights"])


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
          resume: str | Path | None = None, resume_force: bool = False) -> dict:
    """Train to the total budget and publish the validation-selected model last."""
    root = output_root(cfg, root)
    cfg = configure_data(cfg, None, None)
    directory = root / cfg["name"]
    digest = config_hash(cfg)
    saved = load_resume(directory, resume, digest, resume_force)
    interval = cfg.get("checkpoint_every_min", 20) * 60
    max_steps = cfg.get("max_steps")
    budget = cfg["minutes"] * 60 if max_steps is None else None
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("checkpoint_every_min must be positive")
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be a positive integer")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("minutes must be positive")

    device = select_device(device_name)
    cuda = device.type == "cuda"
    amp = cuda and cfg["amp"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    sampler = random.Random(seed)
    if cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats(device)
    train_data, val_data, test_data = _datasets(cfg, root, saved)
    stats = FieldStats(**saved["stats"]) if saved else FieldStats.fit(train_data)
    model = _model(cfg, stats, root, saved).to(device).train()
    stats = stats.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # Preserve the original fixed learning rate, including on resumed steps.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps, total, elapsed = 0, 0.0, 0.0
    best = None
    pending_validation = False
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if amp and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        steps, total, elapsed = saved["steps"], saved["loss_sum"], saved["elapsed_s"]
        best = saved["best"]
        pending_validation = saved["pending_validation"]
        restore_rng(saved["rng"], sampler, device)
    directory.mkdir(parents=True, exist_ok=saved is not None)
    del saved
    runs = dict(train_runs=[r.name for r in train_data.runs], val_runs=[r.name for r in val_data.runs],
                test_runs=[r.name for r in test_data.runs])
    info = dict(trainable_params=sum(p.numel() for p in trainable), config=cfg, device=str(device),
                params=sum(p.numel() for p in model.parameters()), config_hash=digest, **runs)
    (directory / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    logger.info("Trainable parameters: %d", info["trainable_params"])
    if best:
        # An explicit last.pt may have come from a different, read-only mount.
        atomic_save(best, directory / "best.pt")

    def peak_mib():
        return torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None

    def finished():
        return steps >= max_steps if max_steps is not None else elapsed >= budget

    def snapshot():
        return dict(config=cfg, model=model.state_dict(), stats=vars(stats.to("cpu")))

    def checkpoint(*, pending_validation=False):
        # Include the previous selection so even a lone last.pt is portable.
        atomic_save(dict(**snapshot(), **runs, config_hash=digest,
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         scaler=scaler.state_dict(), rng=capture_rng(sampler, device),
                         steps=steps, loss_sum=total, elapsed_s=elapsed, best=best,
                         pending_validation=pending_validation,
                         best_val_loss=best["report"]["loss"] if best else None),
                    directory / "last.pt")

    def validate():
        nonlocal best
        report = evaluate(model, val_data, stats, cfg, device)
        model.train()
        if best is None or report["loss"] < best["report"]["loss"]:
            best = dict(**snapshot(), report=report, step=steps)
            atomic_save(best, directory / "best.pt")
            if not finished():
                # state_dict tensors alias the live model. Freeze the selection
                # on CPU before the next optimizer update.
                best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)

    if pending_validation:
        validate()
        checkpoint()
    elif not (directory / "last.pt").exists():
        # Publish an initial recovery point even if the first step is interrupted.
        checkpoint()
    if cuda:
        torch.cuda.synchronize(device)
    next_save = (int(elapsed / interval) + 1) * interval
    while not finished():
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        i = sampler.randrange(len(train_data))
        with torch.autocast(device.type, enabled=amp):
            loss = training_loss(model, train_data, i, stats, cfg, device, sampler)
        scalar = loss.item()
        if not math.isfinite(scalar):
            raise FloatingPointError(f"nonfinite loss for {train_data.runs[i].run_id}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=not amp)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            scheduler.step()
        if cuda:
            torch.cuda.synchronize(device)
        steps += 1
        total += scalar
        if steps == 1 or steps % cfg["log_every"] == 0:
            seconds = elapsed + (perf_counter() - start)
            _log(directory, dict(step=steps, seconds=seconds, train_loss=scalar,
                                 it_s=steps / seconds, peak_vram_MiB=peak_mib()))
        elapsed += perf_counter() - start
        if elapsed >= next_save or finished():
            # Validation and checkpoint I/O do not consume the training budget.
            model.zero_grad(set_to_none=True)
            if val_data:
                # Scoring all frames can take minutes. Preserve the consumed
                # budget first so a timeout here repeats only validation.
                checkpoint(pending_validation=True)
                validate()
            checkpoint()
            next_save = (int(elapsed / interval) + 1) * interval
        elif steps == 1:
            checkpoint()

    optimizer.state.clear()
    if best:
        model.load_state_dict(best["model"])
        (directory / "val.json").write_text(json.dumps(best["report"], indent=2), encoding="utf-8")
    test = evaluate(model, test_data, stats, cfg, device) if test_data else None
    if test:
        (directory / "test.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    summary = dict(name=cfg["name"], params=info["params"], budget_s=budget, max_steps=max_steps,
                   seconds=elapsed, steps=steps, it_s=steps / elapsed, peak_vram_MiB=peak_mib(),
                   train_loss=total / steps, val_loss=best["report"]["loss"] if best else None,
                   test_loss=test["loss"] if test else None,
                   val_runs=len(val_data), train_runs=len(train_data), test_runs=len(test_data))
    _log(directory, summary)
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
    parser.add_argument("--max-steps", type=int, help="train for this many total steps instead of minutes")
    args = parser.parse_args(argv)
    n = int(args.n) if args.n and args.n.isdigit() else args.n
    cfg = load_config(args.config or args.profile, args.model, args.example, args.pair, args.stage, n)
    if args.name:
        if Path(args.name).name != args.name or args.name in (".", ".."):
            parser.error("--name must be a single directory name")
        cfg["name"] = args.name
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    cfg = configure_data(cfg, args.data_root, args.index)
    train(cfg, args.device, args.output_dir, resume=args.resume, resume_force=args.resume_force)


if __name__ == "__main__":
    main()
