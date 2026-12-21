"""Pfaff et al. 2010.03409 v4 §3, Tables 1–3. Distinct mesh and world streams.
The paper's multigraph differs from the NVIDIA one-shot, single-relation MeshGraphNet.
"""

import torch
from torch import nn
from scipy.spatial import cKDTree
from .reference import relative, standard, physical, moments, preset


def contact_edges(world, structural, radius):
    """§3.1 Fig 3. Undirected radius pairs, strict cutoff, remove co-mesh pairs, emit both directions."""
    if not radius > 0:
        raise ValueError("need positive radius in position units")
    pairs = cKDTree(world.detach().cpu().double().numpy()).query_pairs(
        radius, output_type="ndarray"
    )
    ij = torch.as_tensor(pairs, dtype=torch.long, device=world.device).T
    if not ij.numel():
        return ij.contiguous()
    ij = ij[:, (world[ij[0]] - world[ij[1]]).norm(dim=-1) < radius]

    def key(edges):
        a, b = edges
        return torch.minimum(a, b) * len(world) + torch.maximum(a, b)

    ij = ij[:, ~torch.isin(key(ij), key(structural))]
    return torch.cat((ij, ij.flip(0)), 1).contiguous()


def noisy_pair(current, future, free, recipe, noise=None):
    """DeepMind dataset.py 72–81. gamma=1 for first-order plate, 0.1 for cloth."""
    if free.shape != current.shape or free.dtype != torch.bool:
        raise ValueError("need free DOFs")
    if noise is None:
        noise = torch.randn_like(current) * recipe["sigma"]
    err = noise.masked_fill(~free, 0)
    return current + err, future + (1 - recipe["gamma"]) * err


def targets(previous, current, future, vm=None):
    """Table 3. Unit-step differences. Stress is not a component of acceleration."""
    if vm is not None:
        return torch.cat((future - current, vm.reshape(len(current), 1)), 1)
    return future - 2 * current + previous


def derivative_loss(pred, truth, normal, free):
    """DM cloth_model.py:74–90. Sum components, average normal nodes only."""
    if normal.dtype != torch.bool or pred.shape != truth.shape or not normal.any():
        raise ValueError("mask or targets")
    keep = free if pred.shape[1] == 3 else torch.cat((free, normal[:, None]), 1)
    return ((pred - truth).square() * keep).sum(1)[normal].mean()


def operators(reference, world, structural, radius):
    """§3.1 relative vectors and magnitudes. Topology is rebuilt from current, never future, positions."""
    edges = contact_edges(world, structural, radius)
    mesh_attr = torch.cat(
        [relative(reference, structural), relative(world, structural)], -1
    )
    return edges, mesh_attr, relative(world, edges)


def fit_statistics(records, recipe, split):
    """Pfaff A.2.1. Frozen pooled training moments are the project equivalent of running moments."""
    if split != "train":
        raise ValueError("train only")
    values = {k: [] for k in ("mesh", "world", "output", "velocity")}
    for r in records:
        cur = r["current"]
        _, mesh, world = operators(
            r["reference"], cur, r["structural"], recipe["radius"]
        )
        values["mesh"].append(mesh)
        if len(world):
            values["world"].append(world)
        values["velocity"].append(cur - r["previous"])
        values["output"].append(
            targets(r["previous"], cur, r["future"], r.get("vm"))[r["normal"]]
        )
    if not values["world"]:
        raise ValueError("need calibration data for contact stream")
    return {
        name: moments([torch.cat(items, 0)], split) for name, items in values.items()
    }


def mlp(inputs, hidden, output, norm=True):
    """§A.2.1. Two hidden ReLU layers and LayerNorm except for the decoder."""
    layers = [
        nn.Linear(inputs, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, output),
    ]
    return nn.Sequential(*(layers + ([nn.LayerNorm(output)] if norm else [])))


class Message(nn.Module):
    """§3.1 Eq. 1. No parameter sharing between physical and contact edges or between steps."""

    def __init__(self, width):
        super().__init__()
        self.updates = nn.ModuleList(mlp(3 * width, width, width) for _ in range(2))
        self.node = mlp(3 * width, width, width)

    def forward(self, nodes, edges, attrs):
        messages = []
        residual = []
        for update, indices, feature in zip(self.updates, edges, attrs, strict=True):
            src, dst = indices
            value = update(torch.cat([feature, nodes[src], nodes[dst]], 1))
            messages.append(torch.zeros_like(nodes).index_add_(0, dst, value))
            residual.append(feature + value)
        return nodes + self.node(torch.cat([nodes, *messages], 1)), residual


class MultiGraph(nn.Module):
    """§3.1–3.3. Optional known motion is external prescribed data, never FE responses."""

    def __init__(
        self, name="meshgraphnet_ar", node_types=9, kinematic=False, recipe=None
    ):
        super().__init__()
        self.recipe = recipe or preset(name)
        self.types = node_types
        self.kinematic = kinematic
        self.plate = self.recipe["mode"] == "plate"
        w = self.recipe["width"]
        self.node = mlp(
            node_types + (0 if self.plate else 3) + 3 * int(kinematic), w, w
        )
        self.mesh = mlp(8, w, w)
        self.world = mlp(4, w, w)
        self.blocks = nn.ModuleList(Message(w) for _ in range(self.recipe["depth"]))
        self.output = mlp(w, w, 4 if self.plate else 3, False)

    def forward(self, r, stats):
        cur = r["current"]
        contact, mesh, world = operators(
            r["reference"], cur, r["structural"], self.recipe["radius"]
        )
        node_type = nn.functional.one_hot(r["type"], self.types).to(cur)
        features = [node_type]
        if not self.plate:
            features.append(standard(cur - r["previous"], stats["velocity"]))
        if self.kinematic:
            features.append((r["prescribed"] - cur).masked_fill(r["free"], 0))
        latent = self.node(torch.cat(features, 1))
        attrs = [
            self.mesh(standard(mesh, stats["mesh"])),
            self.world(standard(world, stats["world"])),
        ]
        for layer in self.blocks:
            edges = [r["structural"], contact]
            if self.training and self.recipe.get("checkpoint", False):
                from torch.utils.checkpoint import checkpoint

                latent, attrs = checkpoint(
                    layer, latent, edges, attrs, use_reentrant=False
                )
            else:
                latent, attrs = layer(latent, edges, attrs)
        return self.output(latent)

    def training_objective(self, r, stats, noise=None):
        if self.plate != ("vm" in r):
            raise ValueError("target type mismatch")
        current, future = noisy_pair(
            r["current"], r["future"], r["free"], self.recipe, noise
        )
        pred = self(dict(r, current=current), stats)
        y = standard(
            targets(r["previous"], current, future, r.get("vm")), stats["output"]
        )
        return derivative_loss(pred, y, r["normal"], r["free"])

    def advance(self, r, stats):
        field = physical(self(r, stats), stats["output"])
        nex = r["current"] + field[:, :3]
        if not self.plate:
            nex = nex + r["current"] - r["previous"]
        return torch.where(r["free"], nex, r["prescribed"]), field[:, 3:]


def rollout(net, initial, stats, clock, prescribed):
    """FE adaptation. Closed loop, uniformly 2 ms. A prescribed history is a boundary input only."""
    if (
        len(clock) < 2
        or len(prescribed) != len(clock) - 1
        or not ((clock.diff() - 2).abs() < 0.01).all()
    ):
        raise ValueError("require consecutive 2 ms steps")
    state = {k: v for k, v in initial.items() if k not in ("future", "vm")}
    series = []
    for boundary in prescribed:
        state["prescribed"] = boundary
        position, _ = net.advance(state, stats)
        state.update(previous=state["current"], current=position)
        series.append(position)
    return torch.stack(series)
