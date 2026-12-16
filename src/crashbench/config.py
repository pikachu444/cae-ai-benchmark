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
    profile = OmegaConf.load(path)
    layers = [OmegaConf.load(path.with_name('defaults.yaml'))]
    if 'extends' in profile:
        layers.append(OmegaConf.load(path.with_name(profile.pop('extends'))))
    cfg = OmegaConf.to_container(OmegaConf.merge(*layers, profile), resolve=True)
    if cfg.get('finetune', {}).get('mode', 'full') not in ('full', 'lora'):
        raise ValueError('finetune.mode must be full or lora')
    return resolve(cfg, model, example, pair, stage, n)
