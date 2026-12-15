"""Train one model for a fixed wall-clock budget, one mesh per optimizer step.

Examples (from the project root):
    python -m train.train experiments/configs/specialist.yaml --model crashtral_s --example E01
    python -m train.train experiments/configs/transfer.yaml --pair E01_E05 --stage pretrain
    python -m train.train experiments/configs/transfer.yaml --pair E01_E05 --stage finetune --n 5
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.common import build_model, load_config, rollout_loss, select_device, weighted_mse
from train.evaluate import evaluate

import torch
from models.data import CrashDataset, FieldStats


def training_loss(model, data, i, stats, cfg, device, rng):
    frames = len(data.times(i))
    if cfg["model"] == "meshgraphnet_ar":
        steps = min(cfg["rollout_steps"], frames - 1)
        start = rng.randrange(frames - steps)
        window = data.sample(i, slice(max(0, start - 1), start + steps + 1)).to(device)
        return rollout_loss(model, window, stats, cfg["weights"], first_frame=start == 0)
    sample = data.sample(i, rng.randrange(1, frames)).to(device)
    out = model(sample.mesh, sample.params, sample.time)
    return weighted_mse(out, stats.normalize(sample.targets), cfg["weights"])


def train(cfg, device_name="cuda", root=Path("experiments/runs")):
    device = select_device(device_name)
    cuda = device.type == "cuda"
    amp = cuda and cfg["amp"]
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    paired = {}
    if "counterpart" in cfg:
        manifest = root / cfg["counterpart"] / "run.json"
        if manifest.exists():
            paired = json.loads(manifest.read_text(encoding="utf-8"))
    train_data = CrashDataset(cfg["index"], "train", cfg["examples"], cfg.get("limit"), seed,
                              run_names=paired.get("train_runs"))
    val_data = CrashDataset(cfg["index"], "val", cfg["examples"], run_names=paired.get("val_runs"))
    absent = set(cfg["examples"]) - {r.example.split("_")[0] for r in train_data.runs}
    if absent:
        raise ValueError(f"no training runs for {sorted(absent)}")
    directory = root / cfg["name"]
    if directory.exists():
        raise FileExistsError(f"run already exists: {directory}. Supply a new --name.")
    stats = FieldStats.fit(train_data)
    model = build_model(cfg, stats)
    if cfg.get("initialize"):
        path = root / cfg["initialize"] / "model.pt"
        source = torch.load(path, map_location="cpu", weights_only=True)
        if (source["config"]["examples"] != cfg["source"]
                or source["config"]["model"] != cfg["model"]):
            raise ValueError("pretraining checkpoint does not match source and architecture")
        model.load_state_dict(source["model"])
        del source
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.to(device).train()
    stats = stats.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    directory.mkdir(parents=True, exist_ok=False)
    info = dict(config=cfg, device=str(device), params=sum(p.numel() for p in model.parameters()),
                train_runs=[r.name for r in train_data.runs],
                val_runs=[r.name for r in val_data.runs])
    (directory / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    def peak_mib():
        return torch.cuda.max_memory_allocated() / 2**20 if cuda else None

    def log(row):
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    # Budget includes sampling, graph construction, optimization and logging.
    # Synchronize at each boundary to avoid timing queued CUDA work.
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    budget = cfg["minutes"] * 60
    steps, total, elapsed = 0, 0.0, 0.0
    while elapsed < budget:
        optimizer.zero_grad(set_to_none=True)
        i = rng.randrange(len(train_data))
        with torch.autocast(device.type, enabled=amp):
            loss = training_loss(model, train_data, i, stats, cfg, device, rng)
        scalar = loss.item()
        if not math.isfinite(scalar):
            raise FloatingPointError(f"nonfinite loss for {train_data.runs[i].run_id}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
        scaler.step(optimizer)
        scaler.update()
        if cuda:
            torch.cuda.synchronize()
        steps += 1
        total += scalar
        elapsed = time.perf_counter() - start
        if steps == 1 or steps % cfg["log_every"] == 0:
            log(dict(step=steps, seconds=elapsed, train_loss=scalar,
                     it_s=steps / elapsed, peak_vram_MiB=peak_mib()))
            elapsed = time.perf_counter() - start

    torch.save(dict(config=cfg, model=model.state_dict(), stats=vars(stats.to("cpu"))),
               directory / "model.pt")
    del optimizer, scaler, loss
    model.zero_grad(set_to_none=True)
    report = None
    if val_data:
        report = evaluate(model, val_data, stats, cfg, device)
        (directory / "val.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = dict(name=cfg["name"], params=info["params"], budget_s=budget, seconds=elapsed,
                   steps=steps, it_s=steps / elapsed, peak_vram_MiB=peak_mib(),
                   train_loss=total / steps, val_loss=report["loss"] if report else None,
                   val_runs=len(val_data), train_runs=len(train_data))
    log(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--example")
    parser.add_argument("--pair")
    parser.add_argument("--stage", choices=["pretrain", "finetune", "scratch"])
    parser.add_argument("--n", choices=["5", "10", "20", "40", "all"])
    parser.add_argument("--index")
    parser.add_argument("--name")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    n = int(args.n) if args.n and args.n.isdigit() else args.n
    cfg = load_config(args.config, args.model, args.example, args.pair, args.stage, n)
    if args.name:
        if Path(args.name).name != args.name or args.name in (".", ".."):
            parser.error("--name must be a single directory name")
        cfg["name"] = args.name
    if args.index:
        cfg["index"] = args.index
    train(cfg, args.device)


if __name__ == "__main__":
    main()
