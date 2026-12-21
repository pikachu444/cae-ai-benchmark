"""Pfaff §3.1-3.3 applied to our mm/ms shells. No observed future at inference."""

import torch
from nemo8.reference import mesh_edges, relative, preset
from nemo8.autoregressive import MultiGraph


def geometry(mesh, params, ex):
    xyz = mesh.coords
    body = torch.zeros(len(xyz), dtype=torch.bool)
    body[mesh.shells[mesh.material_id != 3].flatten()] = True
    moving = (mesh.node_part == 2) & ~body
    fixed = ~(moving | body)
    # crashbench/sims/mesh/front.py:67-88. Ring behind each rail, plus the panel rim.
    if ex in ("E07", "E10"):
        panel = mesh.node_part == (8 if ex == "E10" else 5)
        x, y = xyz[:, 0].abs(), xyz[:, 1].abs()
        rim = (x == x[panel].max()) | (y == y[panel].max())
        ring = (torch.maximum((x - 80).abs(), y) == 20) if ex == "E10" else False
        fixed |= panel & (rim | ring)
    elif ex != "E03":
        raise ValueError("unmapped boundary")
    free = (~fixed)[:, None].expand(-1, 3).clone()
    free[moving, :2] = False
    kind = torch.zeros_like(mesh.node_part, dtype=torch.long)
    kind[fixed] = 1
    kind[moving] = 2
    structural = mesh_edges(mesh.shells, len(xyz), False, mesh.pairs)
    scale = (
        relative(xyz, structural)[:, -1].median() / preset("meshgraphnet_ar")["radius"]
    )
    if not (scale > 0 and moving.any() and body.any()):
        raise ValueError("invalid reference or impactor")
    reference = xyz / scale
    before = reference.clone()
    before[moving, 2] += 2 * params[0] * 10 / scale
    return dict(
        reference=reference,
        structural=structural,
        normal=~fixed,
        free=free,
        type=kind,
        before=before,
        scale=scale,
        body=body,
        moving=moving,
        prescribed=reference,
    )


def pair(g, displacement, j):
    """A single transition with 2 ms increment, j starts at zero."""

    def position(i):
        return g["reference"] + displacement[4 * i] / g["scale"]

    return dict(
        g,
        previous=position(j - 1) if j else g["before"],
        current=position(j),
        future=position(j + 1),
    )


def network():
    return MultiGraph(recipe=dict(preset("meshgraphnet_ar"), checkpoint=True))


def create(name, example, root, device):
    assert name == "meshgraphnet_ar"
    obj = torch.load(root / (example + ".pt"), map_location=device, weights_only=True)
    model = network().to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=device == "cuda")

    def step(i):
        opt.zero_grad(set_to_none=True)
        loss = model.training_objective(obj["pair"], obj["stats"])
        loss.backward()
        opt.step()
        return float(loss.detach())

    return step
