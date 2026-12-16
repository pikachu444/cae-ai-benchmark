from torch import nn
from ._scatter import physicsnemo_scatter
from .surrogates import _Baseline, _LATENT, _STATE


class MeshGraphNetBaseline(_Baseline):
    """Use identical processor checkpoints for direct and autoregressive queries."""

    # Each native segment covers two complete edge/node update pairs.
    _PROCESSOR_SIZE = 16
    _SEGMENTS = _PROCESSOR_SIZE // 2

    def _backbone(self, features: int, checkpointing: bool) -> nn.Module:
        with physicsnemo_scatter():
            from physicsnemo.models.meshgraphnet import MeshGraphNet

        return MeshGraphNet(
            input_dim_nodes=features + (_STATE if self.autoregressive else 0),
            input_dim_edges=5,
            output_dim=_LATENT,
            processor_size=self._PROCESSOR_SIZE,
            hidden_dim_processor=192,
            hidden_dim_node_encoder=192,
            hidden_dim_edge_encoder=192,
            hidden_dim_node_decoder=192,
            # The alternative sum_edge_node_feat is @torch.compile in 2.3.
            # Use the native eager edge MLP on machines without cl/Triton.
            do_concat_trick=False,
            num_processor_checkpoint_segments=self._SEGMENTS if checkpointing else 0,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.checkpointing:
            # PhysicsNeMo 2.3 otherwise invokes the checkpoint wrapper even
            # during evaluation. Its zero-segment path runs the stack once.
            self.net.processor._set_checkpoint_segments(self._SEGMENTS if mode else 0)
        return self
