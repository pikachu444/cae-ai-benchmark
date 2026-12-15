"""Time-conditioned shell surrogate, following the Armadillo hierarchy."""

from collections import OrderedDict
from math import pi

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.data import Mesh, PARAM_DIM
from .patching import PatchLayout, build_patches


def _mean(values: Tensor, groups: Tensor, count: int) -> Tensor:
    # Pool in fp32, including under autocast.
    sums = values.new_zeros((count, values.size(1)), dtype=torch.float32)
    sums.index_add_(0, groups, values.float())
    return sums / torch.bincount(groups, minlength=count)[:, None]


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.modulate = nn.Linear(width, 4 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = _mlp(width, 4 * width, width)

    def forward(self, tokens, condition, allowed):
        scale, shift, ff_scale, ff_shift = self.modulate(condition).chunk(4, -1)
        x = self.norm(tokens) * (1 + scale) + shift
        qkv = self.qkv(x).reshape(len(x), 3, self.heads, -1)
        q, k, v = qkv.permute(1, 2, 0, 3).unsqueeze(1).unbind(0)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        tokens = tokens + self.out(context.transpose(1, 2).reshape_as(tokens))
        return tokens + self.ff(self.norm(tokens) * (1 + ff_scale) + ff_shift)


def _rotate(xyz, vector):
    """Rotate by the unit quaternion proportional to (1, vector)."""
    quat = F.normalize(torch.cat((torch.ones_like(vector[..., :1]), vector), -1), dim=-1)
    q = quat[..., 1:]
    twice_cross = 2 * torch.linalg.cross(q, xyz)
    return xyz + quat[..., :1] * twice_cross + torch.linalg.cross(q, twice_cross)


class MotionDecoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rigid = _mlp(width, 96, 6)
        self.bending = nn.Linear(width, 30)
        # Start close to identity even on a long beam with little transverse motion.
        for layer in (self.rigid[-1], self.bending):
            nn.init.normal_(layer.weight, std=1e-3)
            nn.init.zeros_(layer.bias)

    def forward(self, patch, part, layout, patch_centers, part_centers, local, scale):
        neighbors = layout.node_patches.clamp_min(0)
        patch_motion = self.rigid(patch).float()
        part_motion = self.rigid(part).float()[layout.patch_part]
        patch_shift, patch_rot = patch_motion[neighbors].chunk(2, -1)
        part_shift, part_rot = part_motion[neighbors].chunk(2, -1)
        offset = (patch_centers - part_centers[layout.patch_part])[neighbors]
        # Compose finite rotations in mm, then express the correction in target units.
        moved = _rotate(local, patch_rot) + patch_shift * scale + offset
        rigid = part_shift + (_rotate(moved, part_rot) - (local + offset)) / scale
        x, y, z = (local / 32).unbind(-1)
        basis = torch.stack((torch.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, x*z, y*z), -1)
        coeff = self.bending(patch).view(-1, 3, 10)[neighbors]
        return rigid + (coeff * basis.unsqueeze(-2)).sum(-1)


class CrashtralLite(nn.Module):
    """One undeformed mesh and one query in ms, returning normalized fields."""

    # Model width, attention heads, depth.
    SIZES = {"S": (224, 7, 6), "M": (384, 12, 12)}

    def __init__(self, size="S", checkpointing=True, patch_size=48):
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
        key = (mesh.key, self.patch_size)
        if key not in self._layouts:
            self._layouts[key] = build_patches(mesh, self.patch_size)
            if len(self._layouts) > 128:
                self._layouts.popitem(last=False)
        self._layouts.move_to_end(key)
        layout = self._layouts[key]
        return layout if not mesh.coords.is_cuda else layout.to(mesh.coords.device)

    def forward(self, mesh: Mesh, params: Tensor, time: Tensor) -> dict[str, Tensor]:
        layout = self.layout(mesh)
        p, b = len(layout.patch_part), len(layout.part_ids)
        corners = mesh.coords[mesh.shells]
        centers = corners.mean(1)
        pc = _mean(centers, layout.element_patch, p)
        bc = _mean(pc, layout.patch_part, b)
        normals = F.normalize(torch.linalg.cross(corners[:, 2] - corners[:, 0],
                                               corners[:, 3] - corners[:, 1]), dim=-1)
        material = mesh.material_id.float()[:, None]
        features = torch.cat(((corners - centers[:, None]).flatten(1) / 4,
                              (centers - pc[layout.element_patch]) / 32, normals,
                              mesh.thickness[:, None], material.sin(), material.cos()), -1)
        patch = _mean(self.point(features), layout.element_patch, p)
        part = _mean(patch, layout.patch_part, b)
        ends = mesh.coords[mesh.pairs]
        weld = self.connector(torch.cat((ends.mean(1) / 100,
                                         (ends[:, 0] - ends[:, 1]).abs() / 4), -1))
        tokens = torch.cat((patch + self.position(pc / 100) + self.kind[0],
                            part + self.position(bc / 100) + self.kind[1],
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
        patch, part = self.norm(tokens[:p + b]).split((p, b))

        # Sparse node-to-patch cross-attention. Distance is a soft locality prior.
        near = layout.node_patches.clamp_min(0)
        local = mesh.coords[:, None] - pc[near]
        node_input = torch.cat((mesh.coords / 100, local[:, 0] / 32), -1)
        keys, values = self.key_value(patch).chunk(2, -1)
        logits = (self.query(node_input)[:, None] * keys[near]).sum(-1) / 8
        logits = logits.float() - (local / 32).square().sum(-1)
        weights = logits.masked_fill(layout.node_patches < 0, -torch.inf).softmax(1)[..., None]
        context = (weights * values[near]).sum(1)
        motion = self.motion(patch, part, layout, pc, bc, local, self.displacement_scale)
        residual = self.node(torch.cat((node_input, context), -1))
        displacement = (weights * motion).sum(1) + 0.1 * residual
        fields = self.element(torch.cat((features, values[layout.element_patch],
                                         context[mesh.shells].mean(1)), -1))
        return {"displacement": displacement, "von_mises": fields[:, 0],
                "plastic_strain": fields[:, 1]}
