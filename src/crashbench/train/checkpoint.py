"""Portable training snapshots, including the independent run/frame sampler."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


def atomic_save(payload: dict, path: Path) -> None:
    """Leave the previous snapshot intact if serialization is interrupted."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(payload, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def config_hash(cfg: dict) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_resume(directory: Path, resume: str | Path | None, digest: str, force: bool) -> dict | None:
    """model.pt is published last, and also marks completed pre-resume runs."""
    last = directory / "last.pt"
    if (directory / "model.pt").exists() or (directory.exists() and (not resume or not last.is_file())):
        raise FileExistsError(f"run already exists: {directory}. Supply a new --name.")
    if not resume or (resume == "auto" and not last.exists()):
        return None
    path = last if resume == "auto" else Path(resume)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "config_hash" not in state or "optimizer" not in state:
        raise ValueError(f"{path} is not a full training checkpoint. Use last.pt.")
    if state["config_hash"] != digest and not force:
        raise ValueError(f"config hash mismatch for {path}. Use --resume-force to override.")
    return state


def capture_rng(sampler: random.Random, device: torch.device) -> dict:
    # Avoid NumPy pickle globals so snapshots load with weights_only=True.
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), sampler=sampler.getstate(),
                numpy=(kind, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state: dict, sampler: random.Random, device: torch.device) -> None:
    random.setstate(state["python"])
    sampler.setstate(state["sampler"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
