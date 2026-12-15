from __future__ import annotations

import torch
from torch import Tensor, nn
from .patching import PatchLayout
from torch.nn import functional as F
from .tokenizer import _mlp


def _rotate(xyz, vector):
    """Rotate by the unit quaternion proportional to (1, vector)."""
    quat = F.normalize(torch.cat((torch.ones_like(vector[..., :1]), vector), -1), dim=-1)
    q = quat[..., 1:]
    twice_cross = 2 * torch.linalg.cross(q, xyz)
    return xyz + quat[..., :1] * twice_cross + torch.linalg.cross(q, twice_cross)


class MotionDecoder(nn.Module):
    """Predict six rigid components and ten quadratic terms per axis at a 32 mm local scale."""
    def __init__(self, width: int) -> None:
        super().__init__()
        self.rigid = _mlp(width, 96, 6)
        self.bending = nn.Linear(width, 30)
        # Start close to identity even on a long beam with little transverse motion.
        for layer in (self.rigid[-1], self.bending):
            nn.init.normal_(layer.weight, std=1e-3)
            nn.init.zeros_(layer.bias)

    def forward(
        self, patch: Tensor, part: Tensor, layout: PatchLayout, patch_centers: Tensor,
        part_centers: Tensor, local: Tensor, scale: Tensor
    ) -> Tensor:
        """Compose patch and part motion before adding quadratic bending."""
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


