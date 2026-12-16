"""Adapt the PhysicsNeMo crash recipe to shell trajectories and static C3D10 fields.

All four networks encode nodes. For shells, the element head reads incident node
latents and the *original* shell data, so a discontinuity across a part or
material boundary need not be averaged away in the targets.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from itertools import accumulate
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from crashbench.data import PARAM_DIM, Mesh


_LATENT = 64
_SHELL = 6  # oriented unit normal, gauge, material, part
_LOCAL = 3 + _SHELL + 1 + 5  # xyz, incident shells, node part, weld features
_TET_LOCAL = 6  # xyz, two incident-part channels and a midside indicator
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


def _tet_features(mesh: Mesh) -> Tensor:
    # Average incident part codes at material interfaces. A boundary node
    # need not have one unique part, unlike the disconnected shell sheets.
    tets = mesh.tets
    parts = mesh.part_id.float()
    codes = torch.stack((parts.sin(), parts.cos()), 1)
    index = tets.reshape(-1, 1).expand(-1, 2)
    incident = codes.new_zeros((len(mesh.coords), 2))
    incident.scatter_reduce_(0, index, codes.repeat_interleave(10, 0), "mean", include_self=False)
    mid = codes.new_zeros((len(mesh.coords), 1))
    mid.index_fill_(0, tets[:, 4:].flatten(), 1)
    return torch.cat((mesh.coords / 100, incident, mid), 1)


# CalculiX C3D10, CCX 2.23 manual §6.2.7, Fig. 63. Columns 4..9
# correspond to corner pairs 01, 12, 20, 03, 13, 23 in that order.
_TET_EDGES = ((0, 4), (4, 1), (1, 5), (5, 2), (2, 6), (6, 0),
              (0, 7), (7, 3), (1, 8), (8, 3), (2, 9), (9, 3))
_FACE_LINKS = ((4, 5), (5, 6), (6, 4), (4, 7), (7, 8), (8, 4),
               (5, 8), (8, 9), (9, 5), (6, 7), (7, 9), (9, 6))


def _edges(mesh: Mesh, *, face_diagonals: bool = False) -> tuple[Tensor, Tensor]:
    """Unique bidirectional element edges plus any explicit, flagged welds."""
    n = len(mesh.coords)
    if mesh.tets is None:
        i, j = mesh.shells.flatten(), mesh.shells.roll(-1, dims=1).flatten()
    else:
        links = _TET_EDGES + _FACE_LINKS if face_diagonals else _TET_EDGES
        columns = mesh.tets.new_tensor(links)
        i, j = mesh.tets[:, columns].reshape(-1, 2).T
    ids = torch.unique(torch.minimum(i, j) * n + torch.maximum(i, j))
    sides = torch.stack((ids // n, ids % n), dim=1)
    edges = torch.cat((sides, mesh.pairs)) if len(mesh.pairs) else sides
    edge_index = torch.cat((edges, edges.flip(1))).T.contiguous()
    src, dst = edges.T
    delta = (mesh.coords[dst] - mesh.coords[src]) / 4
    # Only the direction changes on a reverse edge.
    attr = delta.new_empty((2 * len(edges), 5))
    forward, reverse = attr.chunk(2)
    forward[:, :3] = delta
    forward[:, 3] = delta.norm(dim=1)
    forward[:, 4] = 0
    forward[len(sides):, 4] = 1
    reverse[:, :3] = -delta
    reverse[:, 3:] = forward[:, 3:]
    return edge_index, attr


def _per_mesh(meshes: list[Mesh], extract):
    """Reuse geometry for frames of one run without retaining GPU tensors across batches."""
    cache = {}
    for mesh in meshes:
        key = id(mesh)
        if key not in cache:
            cache[key] = extract(mesh)
        yield cache[key]


def _routing(meshes: list[Mesh], sizes: list[int]):
    if len(meshes) == 1:
        return [0], meshes[0].shells.new_zeros(sizes[0]), meshes[0].shells
    offsets = list(accumulate(sizes, initial=0))[:-1]
    batch = torch.cat([m.shells.new_full((n,), i) for i, (m, n) in enumerate(zip(meshes, sizes))])
    shells = torch.cat([m.shells + offset for m, offset in zip(meshes, offsets, strict=True)])
    return offsets, batch, shells


class _GraphCache:
    """Bound geometry storage independently of dataset size and batch probing."""

    _LIMIT = 32 * 2**20  # bytes each for individual geometries and the last packed batch

    def __init__(self, face_diagonals=False):
        self.face_diagonals = face_diagonals
        self.edges = OrderedDict()
        self.nbytes = 0
        self.last = None

    def _get(self, mesh, key):
        if key in self.edges:
            self.edges.move_to_end(key)
            return self.edges[key]
        pair = _edges(mesh, face_diagonals=self.face_diagonals)
        self.edges[key] = pair
        self.nbytes += sum(t.nbytes for t in pair)
        while self.nbytes > self._LIMIT:
            _, old = self.edges.popitem(last=False)
            self.nbytes -= sum(t.nbytes for t in old)
        return pair

    def pack(self, meshes, sizes):
        from torch_geometric.data import Data

        # Mesh keys hash coordinates, connectivity and connectors on the host.
        # Device copies of the same run can use the same immutable tensors.
        # Inference tensors cannot subsequently be saved for backward.
        inference = torch.is_inference_mode_enabled()
        keys = tuple((m.key, m.coords.device, m.coords.dtype, inference) for m in meshes)
        if self.last is not None and self.last[0] == keys:
            return self.last[1]
        self.last = None
        offsets, batch, shells = _routing(meshes, sizes)
        pieces = [self._get(m, k) for m, k in zip(meshes, keys, strict=True)]
        if len(pieces) == 1:
            edge_index, attr = pieces[0]
        else:
            edges, attrs = zip(*pieces)
            edge_index = torch.cat([e + off if off else e for e, off in zip(edges, offsets, strict=True)], 1)
            attr = torch.cat(attrs)
        graph = Data(edge_index=edge_index, num_nodes=len(batch), batch=batch)
        packed = graph, attr, shells
        # Reuse offsets and attributes over all steps of a rollout. Never retain
        # an arbitrarily large probe batch alongside the following batch.
        if sum(t.nbytes for t in (edge_index, attr, batch, shells)) <= self._LIMIT:
            self.last = keys, packed
        return packed


def _condition(params: Tensor, time: Tensor) -> Tensor:
    ramp = time.reshape(-1, 1) / 20  # milliseconds, fixed across trajectories
    phase = math.pi * torch.cat((ramp, 4 * ramp), 1)
    return torch.cat((params, ramp, phase.sin(), phase.cos()), 1)


class _Baseline(nn.Module):
    def __init__(self, name: str, checkpointing: bool, *, static_param_dim: int | None = None,
                 face_diagonals: bool = False) -> None:
        super().__init__()
        self.name = name
        self.checkpointing = checkpointing
        self.autoregressive = name == "meshgraphnet_ar"
        self.static = static_param_dim is not None
        self.local_dim = _TET_LOCAL if self.static else _LOCAL
        self.global_dim = static_param_dim if self.static else _GLOBAL
        features = self.local_dim + self.global_dim
        self.net = self._backbone(features, checkpointing)
        self._graphs = _GraphCache(face_diagonals) if name.startswith("meshgraphnet") else None

        self.node_head = nn.Linear(_LATENT, 3)
        self.shell_head = None if self.static else nn.Sequential(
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
        if any((m.tets is not None) != self.static for m in mesh):
            raise ValueError("mesh type does not match the model's static configuration")
        sizes = [len(m.coords) for m in mesh]
        if self._graphs is None:
            _, batch, shells = _routing(mesh, sizes)
        else:
            graph, attr, shells = self._graphs.pack(mesh, sizes)
            batch = graph.batch
        if self.static:
            local = tuple(_per_mesh(mesh, _tet_features))
            condition = params
        else:
            local, shell = zip(*_per_mesh(mesh, _local_features))
            condition = _condition(params, time)
        nodes = local[0] if single else torch.cat(local)
        if self.name != "geotransolver":
            nodes = torch.cat((nodes, condition[batch]), 1)

        if self.name in {"transolver", "geotransolver", "figconvunet"}:
            latent = self._points(mesh, nodes, condition, sizes)
        else:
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
            # Both variants checkpoint processor segments in the native backbone.
            latent = self.net(nodes, attr, graph)

        displacement = self.node_head(latent)
        if self.static:
            if single:
                return {"displacement": displacement}
            return [{"displacement": u} for u in displacement.split(sizes)]
        pooled = latent[shells].mean(1)
        shell = shell[0] if single else torch.cat(shell)
        fields = self.shell_head(torch.cat((pooled, shell.to(pooled.dtype)), 1))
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


