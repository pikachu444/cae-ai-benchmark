from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F
from .tokenizer import _mlp


class Block(nn.Module):
    """Conditioned attention with joint QKV and a fourfold feed-forward expansion."""
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.modulate = nn.Linear(width, 4 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = _mlp(width, 4 * width, width)

    def forward(self, tokens: Tensor, condition: Tensor, allowed: Tensor) -> Tensor:
        """Each sample has its own modulation vector and token visibility mask."""
        batch, length, _ = tokens.shape
        scale, shift, ff_scale, ff_shift = self.modulate(condition)[:, None].chunk(4, -1)
        x = self.norm(tokens) * (1 + scale) + shift
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        tokens = tokens + self.out(context.transpose(1, 2).reshape_as(tokens))
        return tokens + self.ff(self.norm(tokens) * (1 + ff_scale) + ff_shift)


