"""Adapt the PhysicsNeMo crash recipe to nodal and shell-centred supervision.

All four networks encode nodes. The shared element head reads incident node
latents and the *original* shell data, so a discontinuity across a part or
material boundary need not be averaged away in the targets.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import accumulate
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from crashbench.data import PARAM_DIM, Mesh


_LATENT = 64
_SHELL = 6  # oriented unit normal, gauge, material, part
_LOCAL = 3 + _SHELL + 1 + 5  # xyz, incident shells, node part, weld features
_GLOBAL = PARAM_DIM + 5  # impact parameters, time ramp and two Fourier pairs
_STATE = 9  # displacement, velocity, two shell fields, step duration


def _to_nodes(shells: Tensor, num_nodes: int, values: Tensor) -> Tensor:
    """Average the incident shells, leaving isolated nodes at zero."""
    index = shells.reshape(-1, 1).expand(-1, values.shape[1])
    result = values.new_zeros((num_nodes, values.shape[1]))
    return result.scatter_reduce_(
        0, index, values.repeat_interleave(4, dim=0), "mean", include_self=False
    )


def _local_features(mesh: Mesh) -> tuple[Tensor, Tensor]:
    a, b, c, d = mesh.coords[mesh.shells].unbind(1)
    normal = F.normalize(torch.linalg.cross(c - a, d - b), dim=1)
    shell = torch.cat(
        (normal, mesh.thickness[:, None], mesh.material_id[:, None] / 4,
         mesh.part_id[:, None] / 10), dim=1
    )

    # Include both endpoint directions for point-cloud networks too.
    src = mesh.pairs.flatten()
    dst = mesh.pairs.flip(1).flatten()
    offset = (mesh.coords[dst] - mesh.coords[src]) / 4  # nominal shell edge, mm
    partner = mesh.parts.flip(1).reshape(-1, 1) / 10
    weld = mesh.coords.new_zeros((len(mesh.coords), 5))
    weld.index_add_(0, src, torch.cat((torch.ones_like(partner), offset, partner), 1))
    local = torch.cat(
        (mesh.coords / 100, _to_nodes(mesh.shells, len(mesh.coords), shell), mesh.node_part[:, None] / 10, weld),
        dim=1,
    )
    return local, shell


def _edges(mesh: Mesh) -> tuple[Tensor, Tensor]:
    """Unique bidirectional perimeter edges and explicit, flagged weld edges."""
    n = len(mesh.coords)
    i, j = mesh.shells.flatten(), mesh.shells.roll(-1, dims=1).flatten()
    ids = torch.unique(torch.minimum(i, j) * n + torch.maximum(i, j))
    sides = torch.stack((ids // n, ids % n), dim=1)
    edges = torch.cat((sides, mesh.pairs))
    edge_index = torch.cat((edges, edges.flip(1))).T.contiguous()
    src, dst = edge_index
    delta = (mesh.coords[dst] - mesh.coords[src]) / 4
    is_weld = delta.new_zeros((len(edges), 1))
    is_weld[len(sides):] = 1
    attr = torch.cat((delta, delta.norm(dim=1, keepdim=True), is_weld.repeat(2, 1)), 1)
    return edge_index, attr


def _per_mesh(meshes: list[Mesh], extract):
    """Reuse geometry for frames of one run without retaining GPU tensors across batches."""
    cache = {}
    for mesh in meshes:
        key = id(mesh)
        if key not in cache:
            cache[key] = extract(mesh)
        yield cache[key]


def _graph(meshes: list[Mesh], offsets: list[int], batch: Tensor):
    """Build a disjoint PyG graph, computing shared frames' topology just once."""
    from torch_geometric.data import Data

    edges, attributes = zip(*_per_mesh(meshes, _edges))
    edge_index = torch.cat([edge + offset for edge, offset in zip(edges, offsets, strict=True)], 1)
    return Data(edge_index=edge_index, num_nodes=len(batch), batch=batch), torch.cat(attributes)


def _condition(params: Tensor, time: Tensor) -> Tensor:
    ramp = time.reshape(-1, 1) / 20  # milliseconds, fixed across trajectories
    phase = math.pi * torch.cat((ramp, 4 * ramp), 1)
    return torch.cat((params, ramp, phase.sin(), phase.cos()), 1)


class _Baseline(nn.Module):
    def __init__(self, name: str, checkpointing: bool) -> None:
        super().__init__()
        self.name = name
        self.checkpointing = checkpointing
        self.autoregressive = name == "meshgraphnet_ar"
        features = _LOCAL + _GLOBAL
        self.net = self._backbone(features, checkpointing)

        self.node_head = nn.Linear(_LATENT, 3)
        self.shell_head = nn.Sequential(
            nn.Linear(_LATENT + _SHELL, 128), nn.SiLU(), nn.Linear(128, 2)
        )

    def _points(
        self, meshes: list[Mesh], nodes: Tensor, condition: Tensor, sizes: list[int],
    ) -> Tensor:
        """Run native attention/KNN in independent batch lanes, then unpack in input order.

        PhysicsNeMo's point backbones have no padding mask. Bucket the packed
        points by count so no artificial point can enter a slice or neighbor set.
        """
        groups = defaultdict(list)
        for i, count in enumerate(sizes):
            groups[count].append(i)
        parts = nodes.split(sizes)
        results = {}
        for count, indices in groups.items():
            uniform = len(groups) == 1
            points = nodes.view(len(meshes), count, -1) if uniform else torch.stack([parts[i] for i in indices])
            if self.name == "geotransolver":
                # PhysicsNeMo 2.3's time argument is unimplemented. Supply time
                # alongside the impact parameters in the native global tokenizer.
                global_input = condition if uniform else torch.stack([condition[i] for i in indices])
                latent = self.net(points, geometry=points[:, :, :3], global_embedding=global_input[:, None])
            elif self.name == "transolver":
                latent = self.net(fx=points[:, :, 3:], embedding=points[:, :, :3])
            else:
                latent = self.net(torch.stack([meshes[i].coords for i in indices]), points)
            if uniform:
                return latent.flatten(0, 1)
            results.update(zip(indices, latent.unbind(), strict=True))
        return torch.cat([results[i] for i in range(len(meshes))])

    def forward(
        self, mesh: Mesh | list[Mesh], params: Tensor, time: Tensor, *,
        previous: dict[str, Tensor] | list[dict[str, Tensor]] | None = None, dt: Tensor | None = None,
    ) -> dict[str, Tensor] | list[dict[str, Tensor]]:
        """Predict fields for one mesh or a packed batch of independent queries."""
        single = isinstance(mesh, Mesh)
        if single:
            mesh, params = [mesh], params[None]
            if previous is not None:
                previous = [previous]
        sizes = [len(m.coords) for m in mesh]
        offsets = list(accumulate(sizes, initial=0))[:-1]
        batch = torch.cat([m.shells.new_full((len(m.coords),), i) for i, m in enumerate(mesh)])
        shells = torch.cat([m.shells + offset for m, offset in zip(mesh, offsets, strict=True)])
        local, shell = zip(*_per_mesh(mesh, _local_features))
        nodes = torch.cat(local)
        condition = _condition(params, time)
        if self.name != "geotransolver":
            nodes = torch.cat((nodes, condition[batch]), 1)

        if self.name in {"transolver", "geotransolver", "figconvunet"}:
            latent = self._points(mesh, nodes, condition, sizes)
        else:
            graph, attr = _graph(mesh, offsets, batch)
            if self.autoregressive:
                if previous is None or dt is None:
                    raise ValueError("meshgraphnet_ar requires previous fields and dt")
                u = torch.cat([s["displacement"] for s in previous])
                velocity = torch.cat([s["velocity"] if "velocity" in s else torch.zeros_like(s["displacement"])
                                      for s in previous])
                history = torch.stack([torch.cat([s[k] for s in previous])
                                       for k in ("von_mises", "plastic_strain")], 1)
                node_dt = dt.reshape(-1)[batch, None]
                nodes = torch.cat((nodes, u, velocity, _to_nodes(shells, len(batch), history), node_dt), 1)
            if self.autoregressive and self.checkpointing and self.training:
                latent = checkpoint(self.net, nodes, attr, graph, use_reentrant=False)
            else:
                latent = self.net(nodes, attr, graph)

        displacement = self.node_head(latent).float()
        pooled = latent[shells].mean(1)
        fields = self.shell_head(torch.cat((pooled, torch.cat(shell)), 1)).float()
        if self.autoregressive:
            # Semi-implicit Euler for position, first-order rates for shell fields.
            displacement = u + node_dt * (velocity + node_dt * displacement)
            fields = history + node_dt[shells[:, 0]] * fields
        outputs = [
            dict(displacement=u_i, von_mises=y_i[:, 0], plastic_strain=y_i[:, 1])
            for u_i, y_i in zip(displacement.split(sizes), fields.split([len(m.shells) for m in mesh]),
                                strict=True)
        ]
        return outputs[0] if single else outputs


