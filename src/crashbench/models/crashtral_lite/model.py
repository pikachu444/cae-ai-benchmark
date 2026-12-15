"""Time-conditioned shell surrogate, following the Armadillo hierarchy."""
from __future__ import annotations

from collections import OrderedDict
from math import pi

import torch
from torch import Tensor, nn
from .backbone import Block
from .decoders import MotionDecoder
from .tokenizer import _mean, _mlp, shell_features
from torch.utils.checkpoint import checkpoint

from crashbench.data import Mesh, PARAM_DIM
from .patching import PatchLayout, build_patches


class CrashtralLite(nn.Module):
    """One undeformed mesh and one query in ms, returning normalized fields.

    Seven octave pairs from pi/64 plus time/32 give 15 time features.
    Positions use 100 mm assembly, 32 mm patch and 4 mm edge scales.
    Four token types start with 0.02 RMS noise. The 64-channel query
    uses sqrt(64) attention scaling; 96/128 are hidden head widths.
    The residual contributes one tenth of its output. The 30 mm default
    displacement scale is replaced by training statistics. Cache at most
    128 layouts; default patches target 48 shells."""

    # Model width, attention heads, depth.
    SIZES = {"S": (224, 7, 6), "M": (384, 12, 12)}

    def __init__(self, size: str = 'S', checkpointing: bool = True, patch_size: int = 48) -> None:
        super().__init__()
        width, heads, depth = self.SIZES[size.upper()]
        self.checkpointing = checkpointing
        self.patch_size = patch_size
        self._layouts = OrderedDict()
        self.register_buffer("frequencies", (pi / 64) * 2.0 ** torch.arange(7))
        # The trainer supplies the three training-split displacement scales in mm.
        self.register_buffer("displacement_scale", torch.full((3,), 30.), persistent=False)
        self.condition = _mlp(PARAM_DIM + 15, width, width)
        self.global_token = nn.Linear(PARAM_DIM, width)
        self.connector = _mlp(6, 64, width)
        self.kind = nn.Parameter(torch.randn(4, width) * .02)
        # Four local corners, offset from patch, shell normal, gauge and material code.
        self.point = _mlp(21, 96, width)
        self.position = nn.Linear(3, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.motion = MotionDecoder(width)
        self.query = _mlp(6, 64, 64)
        self.key_value = nn.Linear(width, 128)
        self.node = _mlp(64 + 6, 96, 3)
        self.element = _mlp(64 + 64 + 21, 128, 2)

    def layout(self, mesh: Mesh) -> PatchLayout:
        # Retain CPU assignments only, so sampling many runs cannot grow VRAM.
        """Cache CPU partitions by mesh identity and transfer routing to the query device."""
        key = (mesh.key, self.patch_size)
        if key not in self._layouts:
            self._layouts[key] = build_patches(mesh, self.patch_size)
            if len(self._layouts) > 128:
                self._layouts.popitem(last=False)
        self._layouts.move_to_end(key)
        layout = self._layouts[key]
        return layout if not mesh.coords.is_cuda else layout.to(mesh.coords.device)

    def forward(self, mesh: Mesh, params: Tensor, time: Tensor, *,
                previous: dict[str, Tensor] | None = None, dt: Tensor | None = None) -> dict[str, Tensor]:
        """Predict normalized displacement, stress and plastic strain at one time."""
        layout = self.layout(mesh)
        features, patch_centers, part_centers = shell_features(mesh, layout)
        patch_count, part_count = len(patch_centers), len(part_centers)
        patch = _mean(self.point(features), layout.element_patch, patch_count)
        part = _mean(patch, layout.patch_part, part_count)
        ends = mesh.coords[mesh.pairs]
        weld = self.connector(torch.cat((ends.mean(1) / 100,
                                         (ends[:, 0] - ends[:, 1]).abs() / 4), -1))
        tokens = torch.cat((patch + self.position(patch_centers / 100) + self.kind[0],
                            part + self.position(part_centers / 100) + self.kind[1],
                            self.global_token(params)[None] + self.kind[2],
                            weld + self.kind[3]))
        phase = time * self.frequencies
        condition = self.condition(torch.cat((params, time.reshape(1) / 32,
                                              phase.sin(), phase.cos())))
        for block in self.blocks:
            if self.training and self.checkpointing:
                tokens = checkpoint(block, tokens, condition, layout.allowed, use_reentrant=False)
            else:
                tokens = block(tokens, condition, layout.allowed)
        patch, part = self.norm(tokens[:patch_count + part_count]).split((patch_count, part_count))

        # Sparse node-to-patch cross-attention. Distance is a soft locality prior.
        near = layout.node_patches.clamp_min(0)
        local = mesh.coords[:, None] - patch_centers[near]
        node_input = torch.cat((mesh.coords / 100, local[:, 0] / 32), -1)
        keys, values = self.key_value(patch).chunk(2, -1)
        logits = (self.query(node_input)[:, None] * keys[near]).sum(-1) / 8
        logits = logits.float() - (local / 32).square().sum(-1)
        weights = logits.masked_fill(layout.node_patches < 0, -torch.inf).softmax(1)[..., None]
        context = (weights * values[near]).sum(1)
        motion = self.motion(patch, part, layout, patch_centers, part_centers, local, self.displacement_scale)
        residual = self.node(torch.cat((node_input, context), -1))
        displacement = (weights * motion).sum(1) + 0.1 * residual
        fields = self.element(torch.cat((features, values[layout.element_patch],
                                         context[mesh.shells].mean(1)), -1))
        return {"displacement": displacement, "von_mises": fields[:, 0],
                "plastic_strain": fields[:, 1]}
