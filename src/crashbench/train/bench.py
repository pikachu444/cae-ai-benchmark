"""Measure training throughput with the same batches, precision and optimizer as a sweep."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch

from crashbench.data import CrashDataset, FieldStats
from .batching import Queries, loader, training_loss
from .common import build_model, configure_data, load_config, skip_reason
from .engine import batch_size, initialize, settings, update
from .sampling import EpochSampler


def benchmark(cfg: dict, device: str, steps: int = 50, *, vram_target_gb: float | None = None) -> dict:
    if reason := skip_reason(cfg):
        return dict(model=cfg["model"], status="skipped", reason=reason)
    if steps < 1:
        raise ValueError("steps must be positive")
    cfg = settings(configure_data(cfg, None, None))
    target = vram_target_gb or cfg["vram_target_gb"]
    device = initialize(cfg, device, target)
    cuda = device.type == "cuda"
    amp = cuda and cfg["amp"]
    data = CrashDataset(cfg["index"], "train", cfg["examples"], data_root=cfg.get("data_root"),
                        include_contact_study=cfg.get("data", {}).get("include_contact_study", False))
    data.cache_ram = cfg["cache"] == "ram"
    stats = FieldStats.fit(data)
    model = build_model(cfg, stats).to(device).train()
    if cfg["compile"]:
        model.compile()
    stats = stats.to(device)
    queries = Queries(data, cfg)
    sampler = EpochSampler.create([len(data.times(i)) for i in range(len(data))], cfg, random.Random(cfg["seed"]))
    size = batch_size(model, queries, stats, cfg, device, target, sampler)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"] * math.sqrt(size),
                                  weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    plan = []
    while len(plan) < steps + 1:
        plan.extend(sampler.batches(size))
        sampler.consume(sampler.size)
    batches = loader(queries, plan[:steps + 1], cfg, device)
    samples = 0
    for step, batch in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = training_loss(model, batch.to(device), stats, cfg)
        update(loss, model, optimizer, scaler)
        if step == 0:
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
        else:
            samples += len(batch)
    if cuda:
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    return dict(model=cfg["model"], example=cfg["examples"][0], batch_size=size, steps=steps,
                gpu_name=torch.cuda.get_device_name(device) if cuda else None,
                samples=samples, samples_per_second=samples / seconds, seconds=seconds,
                peak_vram_MiB=torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="crashbench bench", description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--example")
    parser.add_argument("--config", type=Path, default=Path("configs/train/kaggle_specialist.yaml"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--batch-size", type=lambda v: v if v == "auto" else int(v))
    parser.add_argument("--vram-target-gb", type=float)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--cache", choices=("ram", "none"))
    parser.add_argument("--compile", action="store_true", default=None)
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")
    for name in args.models:
        cfg = load_config(args.config, model=name, example=args.example)
        for key in ("batch_size", "vram_target_gb", "num_workers", "cache", "compile"):
            if getattr(args, key) is not None:
                cfg[key] = getattr(args, key)
        result = benchmark(configure_data(cfg, args.data_root, args.index), args.device, args.steps)
        print(json.dumps(result, allow_nan=False), flush=True)
