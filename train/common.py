"""Shared configuration, model interface and temporal prediction rules."""
from __future__ import annotations

import subprocess
from pathlib import Path

import torch
import yaml

from models.data import FIELDS, PARAM_SCALES, FieldStats, Sample


def load_config(path, model=None, example=None, pair=None, stage=None, n=None):
    """Resolve a single experiment from a regime YAML and its common defaults."""
    path = Path(path)
    cfg = yaml.safe_load(path.with_name("defaults.yaml").read_text(encoding="utf-8"))
    cfg.update(yaml.safe_load(path.read_text(encoding="utf-8")))
    model = model or cfg["model"]
    cfg["model"] = model
    models = cfg.pop("models")
    if model not in models:
        raise ValueError(f"select a model from {list(models)}")
    cfg["model_args"] = models[model]
    regime = cfg["regime"]
    if regime != "transfer" and any(v is not None for v in (pair, stage, n)):
        raise ValueError("--pair, --stage and --n apply only to transfer")
    if regime != "specialist" and example is not None:
        raise ValueError("--example applies only to specialist runs")
    if regime == "specialist":
        example = example or cfg["examples"][0]
        if example not in cfg["examples"]:
            raise ValueError(f"unknown specialist {example}")
        cfg["examples"] = [example]
        suffix = example
    elif regime == "generalist":
        suffix = "all"
    elif regime == "transfer":
        pairs = cfg.pop("pairs")
        if pair not in pairs:
            raise ValueError(f"select --pair from {list(pairs)}")
        source, target = pairs[pair]
        if stage not in cfg.pop("stages"):
            raise ValueError("select pretrain, finetune, or scratch")
        cfg.update(stage=stage, source=source, examples=source if stage == "pretrain" else [target])
        suffix = f"{pair}_{stage}"
        if stage == "pretrain" and n is not None:
            raise ValueError("--n is for target runs only")
        if stage != "pretrain":
            if n not in cfg["sizes"]:
                raise ValueError(f"select n from {cfg['sizes']}")
            cfg["limit"] = None if n == "all" else n
            suffix += f"_{n}"
            other = "scratch" if stage == "finetune" else "finetune"
            cfg["counterpart"] = f"{model}_transfer_{pair}_{other}_{n}"
        if stage == "finetune":
            cfg["initialize"] = f"{model}_transfer_{pair}_pretrain"
    else:
        raise ValueError(f"unknown regime {regime}")
    cfg["name"] = f"{model}_{regime}_{suffix}"
    if cfg["minutes"] <= 0 or cfg["rollout_steps"] < 1:
        raise ValueError("budget and rollout length must be positive")
    if set(cfg["weights"]) != set(FIELDS) or min(cfg["weights"].values()) < 0 or not sum(cfg["weights"].values()):
        raise ValueError("supply nonnegative field weights with at least one positive value")
    return cfg


def select_device(name):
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


def build_model(cfg, stats: FieldStats):
    name = cfg["model"]
    if name.startswith("crashtral_"):
        from models.crashtral_lite import CrashtralLite

        model = CrashtralLite(checkpointing=cfg["checkpointing"], **cfg["model_args"])
        model.displacement_scale.copy_(stats.std["displacement"])
        return model
    from models.baselines import build_baseline

    return build_baseline(name, checkpointing=cfg["checkpointing"], **cfg["model_args"])


def weighted_mse(prediction, target, weights):
    return sum(weights[k] * (prediction[k].float() - target[k]).square().mean() for k in FIELDS)


def initial_state(sample: Sample, stats: FieldStats):
    """Known t=0 fields and tool velocity in standard deviations per ms."""
    state = stats.normalize(sample.targets)
    velocity = torch.zeros_like(state["displacement"])
    speed = sample.params[list(PARAM_SCALES).index("velocity")] * PARAM_SCALES["velocity"]
    velocity[sample.mesh.node_part == 2, 2] = -speed / stats.std["displacement"][2]
    return dict(state, velocity=velocity)


def advance(model, mesh, params, time, state, dt):
    pred = model(mesh, params, time, previous=state, dt=dt)
    return dict(pred, velocity=(pred["displacement"] - state["displacement"]) / dt)


def rollout_loss(model, window, stats, weights, *, first_frame):
    """Differentiate through every forecast. Only the seed state uses observations."""
    y = stats.normalize(window.targets)
    t = window.time
    if first_frame:
        first = Sample(window.mesh, window.params, t[0], {k: v[0] for k, v in window.targets.items()})
        state = initial_state(first, stats)
        start = 1
    else:
        state = {k: v[1] for k, v in y.items()}
        state["velocity"] = (y["displacement"][1] - y["displacement"][0]) / (t[1] - t[0])
        start = 2
    losses = []
    for j in range(start, len(t)):
        state = advance(model, window.mesh, window.params, t[j], state, t[j] - t[j - 1])
        losses.append(weighted_mse(state, {k: v[j] for k, v in y.items()}, weights))
    return torch.stack(losses).mean()
