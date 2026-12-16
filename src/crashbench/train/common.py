from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
import torch
from crashbench.config import load_config
from crashbench.models.registry import build_model
from .losses import advance, initial_state, rollout_loss, weighted_mse

__all__ = ['load_config', 'build_model', 'advance', 'initial_state', 'rollout_loss', 'weighted_mse',
           'select_device', 'output_root', 'configure_data', 'skip_reason']


def output_root(cfg: dict, override: str | Path | None = None) -> Path:
    """Resolve writable output independently of the read-only data mount."""
    default = "/kaggle/working/runs" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else "experiments/runs"
    return Path(override or cfg.get("output_dir") or default)


def configure_data(cfg: dict, data_root: str | Path | None, index: str | Path | None) -> dict:
    """Support a static example tree or a CSV on a separate mount from its stores."""
    cfg = {key: str(value) if isinstance(value, Path) else value for key, value in cfg.items()}
    if data_root is not None:
        cfg["data_root"] = str(data_root)
    if index is not None:
        cfg["index"] = str(index)
    elif cfg.get("data", {}).get("static"):
        if data_root is not None or cfg.get("index") in ("data", "data/index.csv"):
            cfg["index"] = cfg.get("data_root", "data")
    elif data_root is not None or (cfg.get("data_root") and cfg.get("index") == "data/index.csv"):
        cfg["index"] = str(Path(cfg["data_root"]) / "index.csv")
    return cfg


def skip_reason(cfg: dict) -> str | None:
    if cfg.get("data", {}).get("static") and cfg["model"] == "meshgraphnet_ar":
        return "meshgraphnet_ar requires a time series and static runs have only one frame"
    return None


def gpu_id(index: int) -> str:
    """Map a torch CUDA ordinal to the identifier used by nvidia-smi."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu = str(index)
    if visible and visible != "-1":
        ids = visible.split(",")
        if index >= len(ids):
            raise ValueError(f"cuda:{index} is outside CUDA_VISIBLE_DEVICES")
        gpu = ids[index].strip()
    return gpu


def select_device(name: str, vram_target_gb: float | None = None) -> torch.device:
    """Use CPU directly or check memory before CUDA allocation."""
    if name == "cpu":
        return torch.device("cpu")
    device = torch.device(name)
    if device.type != "cuda":
        raise ValueError("use cpu, cuda or cuda:<index>")
    index = device.index or 0
    gpu = gpu_id(index)
    free = int(subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).splitlines()[0])
    target = vram_target_gb * 1024 if vram_target_gb is not None else 4800
    required = min(4608, math.ceil(target + 384))
    if free < required:
        raise RuntimeError(f"GPU has {free} MiB free, need at least {required} MiB")
    torch.cuda.set_device(index)
    total = torch.cuda.get_device_properties(index).total_memory
    # Leave headroom for the CUDA context and allocations beyond the torch pool.
    ceiling = min(target, free - 384) * 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, ceiling / total), index)
    return torch.device("cuda", index)


