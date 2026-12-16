"""CPU-side graph partitioning and attention routing for shells and quadratic tets."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, fields
from itertools import accumulate
from math import ceil, dist

import torch
from torch import Tensor

from crashbench.data import Mesh


@dataclass(frozen=True)
class PatchLayout:
    """Element assignments, sparse node neighbors and token visibility."""
    element_patch: Tensor  # [E] contiguous patch indices
    patch_part: Tensor     # [P] indices into part_ids
    part_ids: Tensor       # [B] raw part IDs
    node_patches: Tensor   # [N,4] incident and nearby patches, -1 for padding
    allowed: Tensor        # SDPA mask, token order: patches, parts, global, welds

    def to(self, device: torch.device | str) -> "PatchLayout":
        """Move the routing tensors to the requested device."""
        return PatchLayout(*(getattr(self, f.name).to(device) for f in fields(self)))


def pack_meshes(meshes: list[Mesh], layouts: list[PatchLayout]) -> tuple[Mesh, PatchLayout]:
    """Offset the sparse decoder indices, keeping dense attention local to each batch row."""
    if len(meshes) == 1:
        return meshes[0], layouts[0]
    shared = all(m is meshes[0] for m in meshes)

    def offset(arrays: list[Tensor], sizes: list[int], *, padded: bool = False) -> Tensor:
        if shared:
            array = arrays[0]
            starts = torch.arange(len(meshes), device=array.device) * sizes[0]
            shifted = array + starts.view((-1,) + (1,) * array.ndim)
            return (torch.where(array < 0, array, shifted) if padded else shifted).flatten(0, 1)
        starts = accumulate(sizes[:-1], initial=0)
        return torch.cat([torch.where(a < 0, a, a + start) if padded else a + start
                          for a, start in zip(arrays, starts, strict=True)])

    nodes = [len(m.coords) for m in meshes]
    patches = [len(layout.patch_part) for layout in layouts]
    parts = [len(layout.part_ids) for layout in layouts]
    mesh = Mesh(torch.cat([m.coords for m in meshes]), offset([m.shells for m in meshes], nodes),
                torch.cat([m.part_id for m in meshes]), torch.cat([m.thickness for m in meshes]),
                torch.cat([m.node_part for m in meshes]), torch.cat([m.material_id for m in meshes]),
                offset([m.pairs for m in meshes], nodes), torch.cat([m.parts for m in meshes]), "batch",
                tets=offset([m.tets for m in meshes], nodes) if meshes[0].tets is not None else None)
    if shared:
        allowed = layouts[0].allowed
    else:
        # Give dummy queries a valid diagonal. Real queries cannot see padding.
        length = max(len(layout.allowed) for layout in layouts)
        eye = torch.eye(length, dtype=torch.bool, device=mesh.coords.device)
        allowed = eye.expand(len(meshes), 1, -1, -1).clone()
        for row, layout in zip(allowed, layouts, strict=True):
            size = len(layout.allowed)
            row[0, :size, :size] = layout.allowed
    layout = PatchLayout(offset([item.element_patch for item in layouts], patches),
                         offset([item.patch_part for item in layouts], parts),
                         torch.cat([item.part_ids for item in layouts]),
                         offset([item.node_patches for item in layouts], patches, padded=True),
                         allowed)
    return mesh, layout


# CalculiX C3D10, local numbering in section 6.2.7 of the 2.23 manual.
# Match all six node IDs, independent of the winding of the two faces.
_TET_FACES = ((0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 7, 8),
              (1, 2, 3, 5, 8, 9), (0, 2, 3, 6, 7, 9))


def _interfaces(element):
    if len(element) == 10:
        for face in _TET_FACES:
            yield tuple(sorted(element[i] for i in face))
    else:
        for i, a in enumerate(element):
            b = element[i - 1]
            if a != b:
                yield min(a, b), max(a, b)


def _partition(elements, part_ids, patch_size):
    """Incremental multi-source BFS, with one initial seed per component.

    Each shared shell edge or tet face costs one hop. A seed's wavefront stops where an
    existing seed is already as close. Retaining ties keeps cells connected.
    """
    owners = defaultdict(list)
    graph = [[] for _ in elements]
    for e, (nodes, pid) in enumerate(zip(elements, part_ids, strict=True)):
        for boundary in _interfaces(nodes):
            neighbors = owners[pid, boundary]
            for other in neighbors:
                graph[e].append(other)
                graph[other].append(e)
            neighbors.append(e)

    distances = [len(elements)] * len(elements)
    labels = [-1] * len(elements)
    patch_parts = []
    for first, pid in enumerate(part_ids):
        if labels[first] != -1:
            continue
        component = []
        seed = first
        remaining = 1
        while remaining:
            label = len(patch_parts)
            patch_parts.append(pid)
            distances[seed] = 0
            labels[seed] = label
            queue = deque([seed])
            while queue:
                current = queue.popleft()
                if seed == first:
                    component.append(current)
                d = distances[current] + 1
                for neighbor in graph[current]:
                    if d < distances[neighbor]:
                        distances[neighbor] = d
                        labels[neighbor] = label
                        queue.append(neighbor)
            if seed == first:
                remaining = ceil(len(component) / patch_size)
            remaining -= 1
            if remaining:
                seed = max(component, key=distances.__getitem__)
    return labels, patch_parts


def _tet_neighbors(n, elements, labels, patch_parts):
    """Prefer the largest incident support, reserving slots for both sides of interfaces."""
    incidence = [defaultdict(int) for _ in range(n)]
    for label, tet in zip(labels, elements, strict=True):
        for node in tet:
            incidence[node][label] += 1
    local = []
    for node, counts in enumerate(incidence):
        if not counts:
            raise ValueError(f"Node {node} has no incident tetrahedron")
        ranked = sorted(counts, key=lambda p: (-counts[p], p))
        primary = {}
        for patch in ranked:
            primary.setdefault(patch_parts[patch], patch)
        nearby = list(dict.fromkeys([*primary.values(), *ranked]))[:4]
        local.append(nearby + [-1] * (4 - len(nearby)))
    return torch.tensor(local)


def build_patches(mesh: Mesh, patch_size: int = 48) -> PatchLayout:
    """Target a mean patch size per connected component, never crossing a part."""
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    elements = mesh.elements.tolist()
    labels, patch_parts = _partition(elements, mesh.part_id.tolist(), patch_size)
    element_patch = torch.tensor(labels, dtype=torch.long)
    ids, patch_part = torch.unique(torch.tensor(patch_parts), return_inverse=True)
    p = len(patch_parts)
    if mesh.tets is not None:
        local = _tet_neighbors(len(mesh.coords), elements, labels, patch_parts)
        trunk = p + len(ids) + 1
        return PatchLayout(element_patch, patch_part, ids, local, torch.ones((trunk, trunk), dtype=torch.bool))

    coords = mesh.coords.detach().cpu()
    centers = coords.new_zeros((p, 3))
    centers.index_add_(0, element_patch, coords[mesh.shells.cpu()].mean(1))
    centers = (centers / torch.bincount(element_patch)[:, None]).tolist()

    incident = [set() for _ in range(len(coords))]
    for label, corners in zip(labels, elements):
        for n in corners:
            incident[n].add(label)
    adjacent = [set() for _ in range(p)]
    for patches in incident:
        for i in patches:
            adjacent[i].update(patches)
    # Prioritize incident patches, then expand one ring on the same sheet.
    # A neighboring surface close in XYZ but detached is never a candidate.
    local = []
    for xyz, pid, patches in zip(coords.tolist(), mesh.node_part.tolist(), incident):
        candidates = set().union(*(adjacent[i] for i in patches if patch_parts[i] == pid))
        nearby = sorted((i for i in candidates if patch_parts[i] == pid),
                        key=lambda i: (i not in patches, dist(xyz, centers[i]), i))[:4]
        if not nearby:
            raise ValueError(f"Node in part {pid} has no incident shell of that part")
        local.append(nearby + [-1] * (4 - len(nearby)))

    # The dense backbone is small (hundreds of tokens). Weld communication
    # is bidirectional and restricted to patches containing an attachment.
    trunk = p + len(ids) + 1
    allowed = torch.zeros((trunk + len(mesh.pairs),) * 2, dtype=torch.bool)
    allowed[:trunk, :trunk] = True
    for w, (nodes, parts) in enumerate(zip(mesh.pairs.tolist(), mesh.parts.tolist())):
        for n, pid in zip(nodes, parts):
            attached = [i for i in incident[n] if patch_parts[i] == pid]
            if not attached:
                raise ValueError(f"Connector {w} does not attach to part {pid} at node {n}")
            allowed[trunk + w, attached] = True
            allowed[attached, trunk + w] = True
    return PatchLayout(element_patch, patch_part, ids, torch.tensor(local), allowed)
