"""YAML configuration with optional parent files beside the selected profile."""
from pathlib import Path
import sysconfig
from omegaconf import OmegaConf


def load_config(path: str | Path, model: str | None = None, example: str | None = None,
                pair: str | None = None, stage: str | None = None, n: int | str | None = None) -> dict:
    """Merge training defaults and resolve interpolations before checkpointing."""
    from .train.regimes import resolve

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
    cfg = OmegaConf.to_container(OmegaConf.merge(defaults, *reversed(layers.values())), resolve=True)
    if cfg.get('finetune', {}).get('mode', 'full') not in ('full', 'lora'):
        raise ValueError('finetune.mode must be full or lora')
    return resolve(cfg, model, example, pair, stage, n)
