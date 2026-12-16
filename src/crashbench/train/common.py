from __future__ import annotations

import os
import subprocess
from pathlib import Path
import torch
from crashbench.config import load_config
from crashbench.models.registry import build_model
from .losses import advance, initial_state, rollout_loss, weighted_mse

__all__ = ['load_config', 'build_model', 'advance', 'initial_state', 'rollout_loss', 'weighted_mse',
           'select_device', 'output_root', 'configure_data']


def output_root(cfg: dict, override: str | Path | None = None) -> Path:
    """Resolve writable output independently of the read-only data mount."""
    default = "/kaggle/working/runs" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else "experiments/runs"
    return Path(override or cfg.get("output_dir") or default)


def configure_data(cfg: dict, data_root: str | Path | None, index: str | Path | None) -> dict:
    """Allow the CSV and the stores it describes to live on separate mounts."""
    cfg = {key: str(value) if isinstance(value, Path) else value for key, value in cfg.items()}
    if data_root is not None:
        cfg["data_root"] = str(data_root)
    if index is not None:
        cfg["index"] = str(index)
    elif data_root is not None or (cfg.get("data_root") and cfg.get("index") == "data/index.csv"):
        cfg["index"] = str(Path(cfg["data_root"]) / "index.csv")
    return cfg


def select_device(name: str) -> torch.device:
    """Use CPU directly or check memory before CUDA allocation."""
    if name == "cpu":
        return torch.device("cpu")
    device = torch.device(name)
    if device.type != "cuda":
        raise ValueError("use cpu, cuda or cuda:<index>")
    index = device.index or 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu = str(index)
    if visible and visible != "-1":
        ids = visible.split(",")
        if index >= len(ids):
            raise ValueError(f"cuda:{index} is outside CUDA_VISIBLE_DEVICES")
        gpu = ids[index].strip()
    free = int(subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).splitlines()[0])
    if free < 4608:
        raise RuntimeError(f"GPU has {free} MiB free, need at least 4608 MiB")
    torch.cuda.set_device(index)
    total = torch.cuda.get_device_properties(index).total_memory
    # Leave headroom for the CUDA context and allocations beyond the torch pool.
    ceiling = min(4800, free - 384) * 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, ceiling / total), index)
    return torch.device("cuda", index)


