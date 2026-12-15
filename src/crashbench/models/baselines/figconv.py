"""PhysicsNeMo FIGConvUNet with bounded grids and native PyTorch KNN."""
from __future__ import annotations

import torch
import torch_scatter
from torch import nn
from torch.utils.checkpoint import checkpoint


def _segment_csr(src, indptr, reduce="sum"):
    # FIGConv's PointFeatureConv groups edges by query via 1-D CSR offsets.
    return torch.segment_reduce(src, reduce, offsets=indptr)


if hasattr(torch_scatter, "segment_csr"):
    from physicsnemo.models.figconvnet import FIGConvUNet
else:
    # PhysicsNeMo 2.3 binds segment_csr at import. Supply the missing symbol
    # only during this import, leaving the project's scatter shim unchanged.
    torch_scatter.segment_csr = _segment_csr
    try:
        from physicsnemo.models.figconvnet import FIGConvUNet
    finally:
        del torch_scatter.segment_csr


class FIGBackbone(nn.Module):
    """Map one mesh to per-node latents on three orthogonal factorized grids."""

    def __init__(self, input_dim: int, output_dim: int, checkpointing: bool = True) -> None:
        super().__init__()
        self.checkpointing = checkpointing
        self.net = FIGConvUNet(
            in_channels=input_dim,
            out_channels=output_dim,
            has_input_features=True,
            use_scalar_output=False,
            hidden_channels=[24, 48, 80, 112],
            num_levels=3,
            kernel_size=3,
            resolution_memory_format_pairs=[
                ("b_xc_y_z", (2, 32, 32)),
                ("b_yc_x_z", (32, 2, 32)),
                ("b_zc_x_y", (32, 32, 2)),
            ],
            pos_encode_dim=8,
            neighbor_search_type="knn",
            knn_k=4,
            to_point_sample_method="graphconv",
        )

    def forward(self, coords: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # Center in the model's unit cube, preserving physical aspect ratios.
        """Decode factorized grid features at the input nodes."""
        low, high = coords.amin(0), coords.amax(0)
        side = (high - low).amax().clamp_min(1e-6)
        vertices = (coords - (high + low) / 2) / side + 0.5
        inputs = vertices.unsqueeze(0), features.contiguous().unsqueeze(0)
        if self.checkpointing and self.training and torch.is_grad_enabled():
            latent, _ = checkpoint(self.net, *inputs, use_reentrant=False)
        else:
            latent, _ = self.net(*inputs)
        return latent[0]
