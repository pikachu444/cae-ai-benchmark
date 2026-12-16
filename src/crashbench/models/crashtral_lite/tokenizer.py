import torch
from torch import Tensor, nn
from torch.nn import functional as F
from crashbench.data import Mesh
from .patching import PatchLayout


def _mean(values: Tensor, groups: Tensor, count: int) -> Tensor:
    # Pool in fp32, including under autocast.
    sums = values.new_zeros((count, values.size(1)), dtype=torch.float32)
    sums.index_add_(0, groups, values.float())
    # The segment count is already known. Avoid a GPU-to-host maximum in bincount.
    sizes = groups.new_zeros((count,)).index_add_(0, groups, torch.ones_like(groups))
    return sums / sizes[:, None]


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def element_features(mesh: Mesh, layout: PatchLayout) -> tuple[Tensor, Tensor, Tensor]:
    """Encode all nodal offsets and the element position relative to its patch."""
    patch_count, part_count = len(layout.patch_part), len(layout.part_ids)
    nodes = mesh.coords[mesh.elements]
    centers = nodes.mean(1)
    patch_centers = _mean(centers, layout.element_patch, patch_count)
    part_centers = _mean(patch_centers, layout.patch_part, part_count)
    features = [(nodes - centers[:, None]).flatten(1) / 4,
                (centers - patch_centers[layout.element_patch]) / 32]
    if mesh.tets is None:
        normals = F.normalize(torch.linalg.cross(nodes[:, 2] - nodes[:, 0],
                                               nodes[:, 3] - nodes[:, 1]), dim=-1)
        features.extend((normals, mesh.thickness[:, None]))
        code = mesh.material_id
    else:
        code = mesh.part_id
    code = code.float()[:, None]
    features = torch.cat((*features, code.sin(), code.cos()), -1)
    return features, patch_centers, part_centers
