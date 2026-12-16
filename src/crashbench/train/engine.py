"""Shared training and throughput measurement primitives."""
from __future__ import annotations

import math
import os
import random

import numpy as np
import torch

from .batching import Batch, training_loss
from .checkpoint import capture_rng, restore_rng
from .common import select_device


def settings(cfg):
    cfg = dict(cfg)
    if cfg.get("max_steps") is not None:
        cfg["stop"] = "max_steps"
    elif "profile_minutes" in cfg and cfg["minutes"] != cfg["profile_minutes"]:
        cfg["stop"] = "time_budget"
    cfg.pop("profile_minutes", None)
    cfg.setdefault("stop", "time_budget")
    cfg.setdefault("cache", "ram" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else "none")
    if cfg["stop"] not in {"max_steps", "time_budget", "convergence"}:
        raise ValueError("unknown stop mode")
    if cfg["cache"] not in ("ram", "none", None, False):
        raise ValueError("cache must be ram or none")
    integers = ["log_every", "ar_frame_stride", "rollout_steps", "max_epochs", "patience", "val_every_epochs"]
    if cfg["stop"] == "max_steps":
        integers.append("max_steps")
    if cfg.get("batch_size", 1) != "auto":
        integers.append("batch_size")
    if cfg.get("frames_per_run_per_epoch") not in ("all", None):
        integers.append("frames_per_run_per_epoch")
    for key in integers:
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("num_workers", "warmup_epochs"):
        if type(cfg.get(key, 0)) is not int or cfg.get(key, 0) < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("max_hours", "vram_target_gb", "val_frame_stride_ms", "checkpoint_every_min"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if cfg["stop"] == "time_budget" and (not math.isfinite(cfg["minutes"]) or cfg["minutes"] <= 0):
        raise ValueError("minutes must be positive")
    if not 0 <= cfg["min_delta_rel"] < 1:
        raise ValueError("min_delta_rel must be in [0, 1)")
    if not isinstance(cfg.get("ar_pushforward", False), bool):
        raise ValueError("ar_pushforward must be a boolean")
    noise = cfg.get("ar_noise_std", 0)
    if type(noise) not in (int, float) or not math.isfinite(noise) or noise < 0:
        raise ValueError("ar_noise_std must be finite and nonnegative")
    return cfg


def initialize(cfg, device_name, target):
    if device_name != "cpu" and torch.cuda.is_initialized():
        # A sweep worker may just have released the preceding model.
        torch.cuda.empty_cache()
    device = select_device(device_name, target)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats(device)
    return device


def batch_size(model, queries, stats, cfg, device, target, sampler):
    """Find the largest feasible batch up to one epoch. Never update model weights."""
    if cfg["batch_size"] != "auto":
        return cfg["batch_size"]
    if device.type != "cuda":
        return 1

    # Use the largest geometry and distinct mesh objects to exercise the mixed-run
    # route. Repeating the same object would underestimate the encoder's cost.
    data = queries.data
    largest = max(range(len(data)), key=lambda i: len(data._open(i)[0].coords))
    _, sample, start = queries[largest, 0]
    buffers = {k: b.clone() for k, b in model.named_buffers()}
    rng = capture_rng(sampler.rng, device)
    # Account for the two lazy AdamW moment tensors and the update workspace.
    reserve = 3 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    limit = min(target * 2**30, torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device))

    def fits(size):
        torch.cuda.reset_peak_memory_stats(device)
        try:
            batch = Batch([(0 if sampler.same_run else i, sample, start) for i in range(size)]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
                loss = training_loss(model, batch, stats, cfg)
            loss.backward()
            torch.cuda.synchronize(device)
            # Reserved (not just allocated) memory: the caching allocator fragments,
            # and the probe often underestimates later mixed batches.
            return torch.cuda.max_memory_reserved(device) + reserve <= limit
        except torch.cuda.OutOfMemoryError:
            return False
        finally:
            model.zero_grad(set_to_none=True)

    try:
        limit_samples = sampler.size
        if sampler.same_run:
            limit_samples = min(max(sampler.counts), sampler.k or sampler.size)
        found = largest_fitting(limit_samples, fits)
        # Keep headroom for variable geometry and allocator fragmentation.
        return max(1, int(found * cfg.get("batch_safety", 0.8)))
    finally:
        for key, buffer in model.named_buffers():
            buffer.copy_(buffers[key])
        restore_rng(rng, sampler.rng, device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def largest_fitting(limit, fits):
    low, high = 0, 1
    while high <= limit and fits(high):
        low, high = high, high * 2
    high = min(high - 1, limit)
    while low < high:
        mid = (low + high + 1) // 2
        if fits(mid):
            low = mid
        else:
            high = mid - 1
    if not low:
        raise RuntimeError("even batch_size=1 exceeds the VRAM target")
    return low


def learning_rate_factor(step, steps_per_epoch, cfg):
    if cfg["stop"] != "convergence":
        return 1.0
    total = cfg["max_epochs"] * steps_per_epoch
    warmup = min(cfg["warmup_epochs"] * steps_per_epoch, total // 2)
    if step < warmup:
        return (step + 1) / warmup
    phase = min(1.0, (step - warmup) / (total - warmup))
    return 0.5 * (1 + math.cos(math.pi * phase))


def update(loss, model, optimizer, scaler):
    scalar = loss.item()
    if not math.isfinite(scalar):
        raise FloatingPointError("nonfinite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scalar, scaler.get_scale() >= scale
