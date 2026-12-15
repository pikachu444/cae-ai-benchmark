"""Low-rank residuals for named linear layers and their subtrees."""
from collections.abc import Sequence
import math

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """Keep the original projection and learn a zero-initialized additive update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Expected positive rank and finite positive alpha')
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.register_buffer('_original', None, persistent=False)

    def forward(self, inputs: Tensor) -> Tensor:
        """Use either the fused projection or the differentiable residual."""
        output = self.base(inputs)
        if self._original is not None:
            return output
        return output + nn.functional.linear(nn.functional.linear(inputs, self.lora_a), self.lora_b) * self.scale

    @torch.no_grad()
    def merge(self) -> None:
        """Fuse for inference while retaining the exact original for restoration."""
        if self._original is None:
            self._original = self.base.weight.clone()
            self.base.weight.add_(self.lora_b @ self.lora_a, alpha=self.scale)

    @torch.no_grad()
    def unmerge(self) -> None:
        """Restore the frozen weight without round-off drift."""
        if self._original is not None:
            self.base.weight.copy_(self._original)
            self._original = None

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        self.unmerge()
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def train(self, mode: bool = True) -> 'LoRALinear':
        """Restore adapter gradients before training."""
        if mode:
            self.unmerge()
        return super().train(mode)


def apply_lora(model: nn.Module, rank: int = 16, alpha: float = 32,
               targets: Sequence[str] = ('qkv', 'out', 'ff')) -> nn.Module:
    """Freeze the network and adapt matching path components or qualified names."""
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, nn.Linear) and any(f'.{key}.' in f'.{name}.' for key in targets)]
    if not layers or any(isinstance(layer, LoRALinear) for layer in model.modules()):
        raise ValueError('Expected an unadapted model with matching Linear layers')
    if not isinstance(rank, int) or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Invalid rank or alpha')
    model.requires_grad_(False)
    for name, layer in layers:
        parent, _, child = name.rpartition('.')
        setattr(model.get_submodule(parent), child, LoRALinear(layer, rank, alpha))
    return model


def configure_finetune(model: nn.Module, cfg: dict) -> None:
    """Install adapters only in the target finetuning stage, including reloads."""
    options = dict(cfg.get('finetune', {}))
    if cfg.get('stage') == 'finetune' and options.pop('mode', 'full') == 'lora':
        apply_lora(model, **options)
