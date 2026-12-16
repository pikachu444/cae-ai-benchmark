"""Factories share (mesh, params, time, *, previous=None, dt=None)."""
from collections.abc import Callable
from torch import nn
from crashbench.data import FieldStats
from .crashtral_lite import CrashtralLite
from .baselines.meshgraphnet import MeshGraphNetBaseline
from .baselines.transolver import TransolverBaseline
from .baselines.geotransolver import GeoTransolverBaseline
from .baselines.figconvunet import FIGConvUNetBaseline

Factory = Callable[..., nn.Module]
MODELS: dict[str, Factory] = {}


def register_model(name: str) -> Callable[[Factory], Factory]:
    """Register a factory without silently shadowing another architecture."""
    def register(factory: Factory) -> Factory:
        if name in MODELS:
            raise ValueError(f'Duplicate model: {name}')
        MODELS[name] = factory
        return factory
    return register


def _crashtral(stats: FieldStats, **options) -> nn.Module:
    model = CrashtralLite(**options)
    model.displacement_scale.copy_(stats.std['displacement'])
    return model


@register_model('crashtral_s')
def _small(stats: FieldStats, size: str = 'S', **options) -> nn.Module:
    return _crashtral(stats, size=size, **options)


@register_model('crashtral_m')
def _medium(stats: FieldStats, size: str = 'M', **options) -> nn.Module:
    return _crashtral(stats, size=size, **options)


def _baseline(name: str, cls: type[nn.Module]) -> Factory:
    return lambda stats, **options: cls(name=name, **options)


for name, wrapper in {'meshgraphnet': MeshGraphNetBaseline, 'meshgraphnet_ar': MeshGraphNetBaseline,
                      'transolver': TransolverBaseline, 'geotransolver': GeoTransolverBaseline,
                      'figconvunet': FIGConvUNetBaseline}.items():
    register_model(name)(_baseline(name, wrapper))


def build_model(cfg: dict, stats: FieldStats) -> nn.Module:
    """Construct the unadapted architecture, including nonpersistent field scales."""
    options = dict(cfg['model_args'])
    if stats.param_names:
        if cfg['model'] == 'meshgraphnet_ar':
            raise ValueError('meshgraphnet_ar requires a time series and cannot train on static data')
        options['static_param_dim'] = len(stats.param_names)
    return MODELS[cfg['model']](stats, checkpointing=cfg['checkpointing'], **options)
