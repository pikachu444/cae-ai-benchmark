"""Hierarchical surrogate for shell trajectories and static tetrahedral meshes."""
from __future__ import annotations

from collections import OrderedDict
from math import pi

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from .backbone import Block
from .decoders import MotionDecoder
from .tokenizer import _mean, _mlp, element_features
from torch.utils.checkpoint import checkpoint

from crashbench.data import Mesh, PARAM_DIM
from .patching import PatchLayout, build_patches, pack_meshes


class CrashtralLite(nn.Module):
    """Return normalized fields for shell queries in ms or static solid parameters.

    Seven octave pairs from pi/64 plus time/32 give 15 time features.
    Positions use 100 mm assembly, 32 mm patch and 4 mm edge scales.
    Four token types start with 0.02 RMS noise. The 64-channel query
    uses sqrt(64) attention scaling; 96/128 are hidden head widths.
    The residual contributes one tenth of its output. The 30 mm default
    displacement scale is replaced by training statistics. Cache at most
    128 layouts; default patches target 48 shells."""

    # Model width, attention heads, depth.
    SIZES = {"S": (224, 7, 6), "M": (384, 12, 12)}

    def __init__(self, size: str = 'S', checkpointing: bool = True, patch_size: int = 48,
                 static_param_dim: int | None = None) -> None:
        super().__init__()
        width, heads, depth = self.SIZES[size.upper()]
        self.checkpointing = checkpointing
        self.patch_size = patch_size
        self._layouts = OrderedDict()
        self.static = static_param_dim is not None
        if not self.static:
            self.register_buffer("frequencies", (pi / 64) * 2.0 ** torch.arange(7))
        # The trainer supplies the three training-split displacement scales in mm.
        self.register_buffer("displacement_scale", torch.full((3,), 30.), persistent=False)
        param_dim = static_param_dim if self.static else PARAM_DIM
        self.condition = _mlp(param_dim if self.static else param_dim + 15, width, width)
        self.global_token = nn.Linear(param_dim, width)
        self.connector = None if self.static else _mlp(6, 64, width)
        self.kind = nn.Parameter(torch.randn(3 if self.static else 4, width) * .02)
        # Tets use ten xyz offsets, a patch offset and a two-channel part code.
        self.point = _mlp(35 if self.static else 21, 96, width)
        self.position = nn.Linear(3, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.motion = None if self.static else MotionDecoder(width)
        self.query = _mlp(6, 64, 64)
        self.key_value = nn.Linear(width, 128)
        self.node = _mlp(64 + 6, 96, 3)
        self.element = None if self.static else _mlp(64 + 64 + 21, 128, 2)

    def layout(self, mesh: Mesh) -> PatchLayout:
        # Retain CPU assignments only, so sampling many runs cannot grow VRAM.
        """Cache CPU partitions by mesh identity and transfer routing to the query device."""
        # Tet incidence depends only on topology. Recompute positions for
        # each morphed geometry in _encode, including all ten nodes per tet.
        key = (mesh.topology_key or mesh.key, self.patch_size)
        if key not in self._layouts:
            self._layouts[key] = build_patches(mesh, self.patch_size)
            if len(self._layouts) > 128:
                self._layouts.popitem(last=False)
        self._layouts.move_to_end(key)
        layout = self._layouts[key]
        return layout if not mesh.coords.is_cuda else layout.to(mesh.coords.device)

    def _encode(self, mesh: Mesh, layout: PatchLayout):
        """Encode geometry once per batch, independent of the query times."""
        features, patch_centers, part_centers = element_features(mesh, layout)
        patch_count, part_count = len(patch_centers), len(part_centers)
        patch = _mean(self.point(features), layout.element_patch, patch_count)
        part = _mean(patch, layout.patch_part, part_count)
        if self.static:
            weld = patch.new_empty((0, patch.size(1)))
        else:
            ends = mesh.coords[mesh.pairs]
            weld = self.connector(torch.cat((ends.mean(1) / 100,
                                             (ends[:, 0] - ends[:, 1]).abs() / 4), -1)) + self.kind[3]
        patch = patch + self.position(patch_centers / 100) + self.kind[0]
        part = part + self.position(part_centers / 100) + self.kind[1]
        return (features, patch_centers, part_centers), (patch, part, weld)

    def forward(self, mesh: Mesh | list[Mesh], params: Tensor, time: Tensor, *,
                previous: dict[str, Tensor] | None = None, dt: Tensor | None = None
                ) -> dict[str, Tensor] | list[dict[str, Tensor]]:
        """Batch sparse geometry as disjoint segments and pad the smaller token sequences."""
        single = isinstance(mesh, Mesh)
        meshes = [mesh] if single else mesh
        if single:
            params = params[None]
        if not meshes or len(meshes) != len(params) or time.numel() != len(meshes):
            raise ValueError("expected one parameter vector and query time per mesh")
        if any((m.tets is not None) != self.static for m in meshes):
            raise ValueError("mesh type does not match the model's static configuration")
        unique = {id(m): m for m in meshes}
        routing = {key: self.layout(m) for key, m in unique.items()}
        layouts = [routing[id(m)] for m in meshes]
        packed, layout = pack_meshes(meshes, layouts)
        patches = [len(item.patch_part) for item in layouts]
        parts = [len(item.part_ids) for item in layouts]
        global_tokens = self.global_token(params) + self.kind[2]
        if len(unique) == 1:
            # Reuse the differentiable point, patch, part and weld embeddings for all frames.
            geometry, (patch, part, weld) = self._encode(meshes[0], layouts[0])
            if len(meshes) > 1:
                geometry = tuple(t.repeat(len(meshes), 1) for t in geometry)
            tokens = torch.cat((patch.expand(len(meshes), -1, -1), part.expand(len(meshes), -1, -1),
                                global_tokens[:, None], weld.expand(len(meshes), -1, -1)), 1)
        else:
            geometry, (patch, part, weld) = self._encode(packed, layout)
            segments = zip(patch.split(patches), part.split(parts),
                           weld.split([len(m.pairs) for m in meshes]), strict=True)
            tokens = pad_sequence([torch.cat((p, r, g[None], w))
                                   for (p, r, w), g in zip(segments, global_tokens, strict=True)],
                                  batch_first=True)
        if self.static:
            condition = self.condition(params)
        else:
            time = time.reshape(-1, 1)
            phase = time * self.frequencies
            condition = self.condition(torch.cat((params, time / 32, phase.sin(), phase.cos()), -1))
        for block in self.blocks:
            if self.training and self.checkpointing and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, condition, layout.allowed, use_reentrant=False)
            else:
                tokens = block(tokens, condition, layout.allowed)
        # Drop global, weld and padding tokens before applying the disjoint decoder.
        trunk = self.norm(torch.cat([row[:p + r] for row, p, r in zip(tokens, patches, parts, strict=True)]))
        sizes = [size for pair in zip(patches, parts, strict=True) for size in pair]
        blocks = trunk.split(sizes)
        patch, part = torch.cat(blocks[::2]), torch.cat(blocks[1::2])
        output = self._decode(packed, layout, patch, part, *geometry)
        if single:
            return output
        nodes = [len(m.coords) for m in meshes]
        shells = [len(m.shells) for m in meshes]
        fields = {k: v.split(nodes if k == "displacement" else shells) for k, v in output.items()}
        return [{k: chunks[i] for k, chunks in fields.items()} for i in range(len(meshes))]

    def _decode(self, mesh: Mesh, layout: PatchLayout, patch: Tensor, part: Tensor,
                features: Tensor, patch_centers: Tensor, part_centers: Tensor) -> dict[str, Tensor]:
        # Sparse node-to-patch cross-attention. Distance is a soft locality prior.
        near = layout.node_patches.clamp_min(0)
        local = mesh.coords[:, None] - patch_centers[near]
        node_input = torch.cat((mesh.coords / 100, local[:, 0] / 32), -1)
        keys, values = self.key_value(patch).chunk(2, -1)
        logits = (self.query(node_input)[:, None] * keys[near]).sum(-1) / 8
        logits = logits.float() - (local / 32).square().sum(-1)
        weights = logits.masked_fill(layout.node_patches < 0, -torch.inf).softmax(1)[..., None]
        context = (weights * values[near]).sum(1)
        residual = self.node(torch.cat((node_input, context), -1))
        if self.static:
            return {"displacement": residual}
        motion = self.motion(patch, part, layout, patch_centers, part_centers, local, self.displacement_scale)
        displacement = (weights * motion).sum(1) + 0.1 * residual
        fields = self.element(torch.cat((features, values[layout.element_patch],
                                         context[mesh.shells].mean(1)), -1))
        return {"displacement": displacement, "von_mises": fields[:, 0],
                "plastic_strain": fields[:, 1]}
