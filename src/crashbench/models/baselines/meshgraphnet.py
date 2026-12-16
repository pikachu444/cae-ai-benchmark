from torch import nn
from ._scatter import physicsnemo_scatter
from .surrogates import _Baseline, _LATENT, _STATE


class MeshGraphNetBaseline(_Baseline):
    """Adapt the native meshgraphnet backbone to shell field queries."""

    def _backbone(self, features: int, checkpointing: bool) -> nn.Module:
        with physicsnemo_scatter():
            from physicsnemo.models.meshgraphnet import MeshGraphNet

        return MeshGraphNet(
            input_dim_nodes=features + (_STATE if self.autoregressive else 0),
            input_dim_edges=5,
            output_dim=_LATENT,
            processor_size=16,
            hidden_dim_processor=192,
            hidden_dim_node_encoder=192,
            hidden_dim_edge_encoder=192,
            hidden_dim_node_decoder=192,
            # The alternative sum_edge_node_feat is @torch.compile in 2.3.
            # Use the native eager edge MLP on machines without cl/Triton.
            do_concat_trick=False,
            num_processor_checkpoint_segments=8 if checkpointing else 0,
        )
