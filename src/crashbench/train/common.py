from __future__ import annotations

import subprocess
import torch
from crashbench.config import load_config
from crashbench.models.registry import build_model
from .losses import advance, initial_state, rollout_loss, weighted_mse

__all__ = ['load_config', 'build_model', 'advance', 'initial_state', 'rollout_loss', 'weighted_mse', 'select_device']


def select_device(name: str) -> torch.device:
    """Use CPU directly or check memory before CUDA allocation."""
    if name == "cpu":
        return torch.device("cpu")
    free = int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).splitlines()[0])
    if free < 4608:
        raise RuntimeError(f"GPU has {free} MiB free, need at least 4608 MiB")
    total = torch.cuda.get_device_properties(0).total_memory
    # Leave headroom for the CUDA context and allocations beyond the torch pool.
    ceiling = min(4800, free - 384) * 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, ceiling / total))
    return torch.device("cuda")


