from torch import nn
from .surrogates import _Baseline, _LATENT


class FIGConvUNetBaseline(_Baseline):
    """Adapt the native figconvunet backbone to shell field queries."""

    def _backbone(self, features: int, checkpointing: bool) -> nn.Module:
        from .figconv import FIGBackbone

        return FIGBackbone(features, _LATENT, checkpointing)
