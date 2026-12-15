"""Adapt the PhysicsNeMo crash recipe to nodal and shell-centred supervision.

All four networks encode nodes. The shared element head reads incident node
latents and the *original* shell data, so a discontinuity across a part or
material boundary need not be averaged away in the targets.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.data import PARAM_DIM, Mesh


_LATENT = 64
_SHELL = 6  # oriented unit normal, gauge, material, part
_LOCAL = 3 + _SHELL + 1 + 5  # xyz, incident shells, node part, weld features
_GLOBAL = PARAM_DIM + 5  # impact parameters, time ramp and two Fourier pairs
_STATE = 9  # displacement, velocity, two shell fields, step duration


def _to_nodes(mesh: Mesh, values: Tensor) -> Tensor:
    """Average the incident shells, leaving isolated nodes at zero."""
    index = mesh.shells.reshape(-1, 1).expand(-1, values.shape[1])
    result = values.new_zeros((len(mesh.coords), values.shape[1]))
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
        (mesh.coords / 100, _to_nodes(mesh, shell), mesh.node_part[:, None] / 10, weld),
        dim=1,
    )
    return local, shell


def _graph(mesh: Mesh):
    """Unique bidirectional perimeter edges and explicit, flagged weld edges."""
    from torch_geometric.data import Data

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
    return Data(edge_index=edge_index, num_nodes=n), attr


def _condition(params: Tensor, time: Tensor) -> Tensor:
    ramp = time.reshape(1) / 20  # milliseconds, fixed across trajectories
    phase = math.pi * torch.cat((ramp, 4 * ramp))
    return torch.cat((params, ramp, phase.sin(), phase.cos()))


class _Baseline(nn.Module):
    def __init__(self, name: str, checkpointing: bool):
        super().__init__()
        self.name = name
        self.checkpointing = checkpointing
        self.autoregressive = name == "meshgraphnet_ar"
        features = _LOCAL + _GLOBAL
        if name in {"meshgraphnet", "meshgraphnet_ar"}:
            from physicsnemo.models.meshgraphnet import MeshGraphNet

            self.net = MeshGraphNet(
                input_dim_nodes=features + (_STATE if self.autoregressive else 0),
                input_dim_edges=5,
                output_dim=_LATENT,
                processor_size=16,
                hidden_dim_processor=192,
                hidden_dim_node_encoder=192,
                hidden_dim_edge_encoder=192,
                hidden_dim_node_decoder=192,
                # The alternative sum_edge_node_feat is @torch.compile in 2.3.
                # Use the native eager edge MLP on machines without cl/Triton.
                do_concat_trick=False,
                num_processor_checkpoint_segments=8 if checkpointing else 0,
            )
        elif name == "transolver":
            from physicsnemo.models.transolver import Transolver

            self.net = Transolver(
                functional_dim=features - 3, embedding_dim=3, out_dim=_LATENT,
                n_layers=8, n_hidden=256, n_head=8, slice_num=32,
                use_te=False, activation_checkpointing=checkpointing,
            )
        elif name == "geotransolver":
            from physicsnemo.models.geotransolver import GeoTransolver

            self.net = GeoTransolver(
                functional_dim=_LOCAL, geometry_dim=3, global_dim=_GLOBAL,
                out_dim=_LATENT, n_layers=8, n_hidden=256, n_head=8, slice_num=32,
                use_te=False, activation_checkpointing=checkpointing,
            )
        elif name == "figconvunet":
            from .figconv import FIGBackbone

            self.net = FIGBackbone(features, _LATENT, checkpointing)
        else:
            raise ValueError(f"Unknown PhysicsNeMo baseline {name!r}")

        self.node_head = nn.Linear(_LATENT, 3)
        self.shell_head = nn.Sequential(
            nn.Linear(_LATENT + _SHELL, 128), nn.SiLU(), nn.Linear(128, 2)
        )

    def forward(
        self, mesh: Mesh, params: Tensor, time: Tensor, *,
        previous: dict[str, Tensor] | None = None, dt: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Predict normalized fields at a query time, or advance one AR step.

        AR velocity uses normalized displacement per ms. Supplying the backward
        difference of the last two predictions keeps the rollout differentiable.
        """
        local, shell = _local_features(mesh)
        condition = _condition(params, time)
        if self.name == "geotransolver":
            # PhysicsNeMo 2.3's time argument is unimplemented. Supply time
            # alongside the impact parameters in the native global tokenizer.
            latent = self.net(
                local[None], geometry=local[None, :, :3],
                global_embedding=condition[None, None],
            )[0]
        else:
            nodes = torch.cat((local, condition.expand(len(local), -1)), 1)
            if self.name == "transolver":
                latent = self.net(fx=nodes[None, :, 3:], embedding=nodes[None, :, :3])[0]
            elif self.name == "figconvunet":
                latent = self.net(mesh.coords, nodes)
            else:
                graph, attr = _graph(mesh)
                if self.autoregressive:
                    if previous is None or dt is None:
                        raise ValueError("meshgraphnet_ar requires previous fields and dt")
                    u = previous["displacement"]
                    velocity = previous.get("velocity", torch.zeros_like(u))
                    history = torch.stack((previous["von_mises"], previous["plastic_strain"]), 1)
                    nodes = torch.cat(
                        (nodes, u, velocity, _to_nodes(mesh, history), dt.expand(len(u), 1)), 1
                    )
                # Keep only step inputs between successive AR calls. Native
                # processor segments also bound the recomputation peak.
                if self.autoregressive and self.checkpointing and self.training:
                    latent = checkpoint(self.net, nodes, attr, graph, use_reentrant=False)
                else:
                    latent = self.net(nodes, attr, graph)

        displacement = self.node_head(latent).float()
        pooled = latent[mesh.shells].mean(1)
        stress, eps = self.shell_head(torch.cat((pooled, shell), 1)).float().unbind(1)
        if self.autoregressive:
            # Semi-implicit Euler for position, first-order rates for shell fields.
            displacement = u + dt * (velocity + dt * displacement)
            stress = previous["von_mises"] + dt * stress
            eps = previous["plastic_strain"] + dt * eps
        return {"displacement": displacement, "von_mises": stress, "plastic_strain": eps}


def build_baseline(name: str, checkpointing: bool = True) -> nn.Module:
    """Build a time-conditional PhysicsNeMo surrogate or the MeshGraphNet AR variant."""
    return _Baseline(name, checkpointing)
