from torch import nn
from .surrogates import _Baseline, _LATENT


class GeoTransolverBaseline(_Baseline):
    """Adapt the native geotransolver backbone to shell field queries."""

    def _backbone(self, features: int, checkpointing: bool) -> nn.Module:
        from physicsnemo.models.geotransolver import GeoTransolver

        return GeoTransolver(
            functional_dim=self.local_dim, geometry_dim=3, global_dim=self.global_dim,
            out_dim=_LATENT, n_layers=8, n_hidden=256, n_head=8, slice_num=32,
            use_te=False, activation_checkpointing=checkpointing,
        )
