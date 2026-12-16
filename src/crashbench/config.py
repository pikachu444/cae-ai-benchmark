"""YAML configuration with optional parent files beside the selected profile."""
import math
from pathlib import Path
import sysconfig
from omegaconf import OmegaConf


def load_profile(path: str | Path) -> dict:
    """Read the complete grid before resolving a single training job."""
    path = Path(path)
    if path.parent == Path("configs/train") and not path.is_file():
        # A GitHub install may run outside a source checkout on Kaggle.
        path = Path(sysconfig.get_path("data")) / "share" / "crashbench" / path
    defaults = OmegaConf.load(path.with_name("defaults.yaml"))
    layers = {}
    while path not in layers:
        profile = OmegaConf.load(path)
        layers[path] = profile
        if "extends" not in profile:
            break
        path = path.with_name(profile.pop("extends"))
    else:
        raise ValueError(f"cyclic training profile inheritance at {path}")
    return OmegaConf.to_container(OmegaConf.merge(defaults, *reversed(layers.values())), resolve=True)


def load_config(path: str | Path, model: str | None = None, example: str | None = None,
                pair: str | None = None, stage: str | None = None, n: int | str | None = None) -> dict:
    """Merge training defaults and resolve interpolations before checkpointing."""
    from .train.regimes import resolve

    cfg = load_profile(path)
    # Keep only this job's cap in the resume hash. Explicit CLI overrides apply afterwards.
    caps = cfg.pop("max_hours_by_model", {})
    if not isinstance(caps, dict):
        raise ValueError("max_hours_by_model must map model names to hours")
    for name, hours in caps.items():
        if name not in cfg["models"]:
            raise ValueError(f"unknown model in max_hours_by_model: {name}")
        if type(hours) not in (int, float) or not math.isfinite(hours) or hours <= 0:
            raise ValueError(f"max_hours_by_model.{name} must be positive and finite")
    selected = model or cfg["model"]
    if selected in caps:
        cfg["max_hours"] = caps[selected]
    if cfg.get('finetune', {}).get('mode', 'full') not in ('full', 'lora'):
        raise ValueError('finetune.mode must be full or lora')
    return resolve(cfg, model, example, pair, stage, n)
