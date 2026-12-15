from torch import nn
from .surrogates import _Baseline, _LATENT


class TransolverBaseline(_Baseline):
    """Adapt the native transolver backbone to shell field queries."""

    def _backbone(self, features: int, checkpointing: bool) -> nn.Module:
        from physicsnemo.models.transolver import Transolver

        return Transolver(
            functional_dim=features - 3, embedding_dim=3, out_dim=_LATENT,
            n_layers=8, n_hidden=256, n_head=8, slice_num=32,
            use_te=False, activation_checkpointing=checkpointing,
        )
