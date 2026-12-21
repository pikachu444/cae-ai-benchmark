"""R = official NVIDIA crash v2.3.0 wrappers. Never release the old scheduler from this module."""

from pathlib import Path
import json, torch
from torch import nn
from .reference import preset, SETTINGS, standard, future_label
from crashbench.models.baselines._scatter import physicsnemo_scatter
from l2_core import fix_fig_axes


class CrashReference(nn.Module):
    """R rollout.py 103–122, 192–244, 393–505. A single FE design per call."""

    def __init__(self, name, future=None, *, bounds=None, upstream_axis=False, design_channels=0):
        super().__init__()
        self.name = name
        self.recipe = preset(name, future)
        self.horizon = self.recipe["future"]
        opts = self.recipe["kwargs"].copy()
        self.design_channels = design_channels
        if design_channels:
            # Adaptation. Replace thickness or query time by normalized design/material fields.
            key = {"meshgraphnet": "input_dim_nodes", "transolver": "functional_dim",
                   "geotransolver": "functional_dim", "figconvunet": "in_channels"}[name]
            opts[key] = 3 + design_channels
            if name in ("geotransolver", "transolver"):
                opts["activation_checkpointing"] = True
        with physicsnemo_scatter():
            if name == "meshgraphnet":
                from physicsnemo.models.meshgraphnet import MeshGraphNet

                self.net = MeshGraphNet(**opts)
            elif name == "transolver":
                from physicsnemo.models.transolver import Transolver

                self.net = Transolver(**opts)
            elif name in ("geotransolver", "geo_bumper"):
                from physicsnemo.models.geotransolver import GeoTransolver

                self.net = GeoTransolver(**opts)
            elif name == "figconvunet":
                from physicsnemo.models.figconvnet import FIGConvUNet

                opts["resolution_memory_format_pairs"] = [
                    (layout, tuple(shape))
                    for layout, shape in opts["resolution_memory_format_pairs"]
                ]
                if bounds is not None:
                    if (
                        set(bounds) != {"aabb_min", "aabb_max"}
                        or not all(len(bounds[k]) == 3 for k in bounds)
                        or not (
                            torch.as_tensor(bounds["aabb_max"])
                            > torch.as_tensor(bounds["aabb_min"])
                        ).all()
                    ):
                        raise ValueError("invalid train bounds")
                    opts.update(bounds)
                self.upstream_axis = upstream_axis
                self.net = fix_fig_axes(
                    FIGConvUNet(**opts), upstream_axis=upstream_axis
                )
            else:
                raise ValueError(name)

    def forward(
        self,
        x,
        thickness=None,
        edge_index=None,
        edge_attr=None,
        frame=None,
        global_features=None,
        design=None,
    ):
        """Coordinates [N,3] are already standardized. No target frame enters the model."""
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError("expected xyz")
        if self.design_channels:
            if design is None or design.shape != (len(x), self.design_channels):
                raise ValueError("missing material or design")
        elif design is not None:
            raise ValueError("base recipe")
        if self.recipe["mode"] == "tc":
            if self.name == "geo_bumper":
                if global_features is None or global_features.shape != (3,):
                    raise ValueError("three measured global features required")
            elif global_features is not None:
                raise ValueError("no global inputs in base TC")
            time = x.new_full((len(x), 1), future_label(frame, self.horizon))
            geometry = x.unsqueeze(0)
            raw = self.net(
                local_embedding=torch.cat((x, time if design is None else design), -1)[None],
                geometry=geometry,
                local_positions=geometry,
                global_embedding=None
                if global_features is None
                else global_features[None, None],
            )[0]
            return torch.cat((x.float() + raw[:, :3].float(), raw[:, 3:]), -1)
        if frame is not None or global_features is not None:
            raise ValueError("one-shot inputs")
        if design is None and (thickness is None or thickness.shape != (len(x), 1)):
            raise ValueError("one normalized nodal thickness")
        feat = torch.cat([x, thickness if design is None else design], 1)
        if self.name == "meshgraphnet":
            from torch_geometric.data import Data

            graph = Data(edge_index=edge_index, num_nodes=len(x))
            raw = self.net(node_features=feat, edge_features=edge_attr, graph=graph)
        elif self.name == "transolver":
            raw = self.net(fx=feat[None], embedding=x[None])[0]
        else:
            raw = self.net(vertices=x[None], features=feat[None])[0][0]
        return raw.reshape(len(x), self.horizon, 3).float() + x[:, None, :].float()


def optimizers(model, rate=None):
    """R train.py:501–522 and utils/optimizers.py:40–62. Shared LR search is a later adaptation."""
    policy = json.loads(SETTINGS.read_text())
    lr = policy["reference_lr"] if rate is None else rate
    kwargs = dict(lr=lr, weight_decay=policy["weight_decay"])
    if model.recipe["optimizer"] == "adam":
        return [
            torch.optim.Adam(
                model.parameters(), lr=lr, fused=next(model.parameters()).is_cuda
            )
        ]
    if model.recipe["optimizer"] != "muon_adamw":
        raise ValueError("unknown recipe")
    matrices = [p for p in model.parameters() if p.requires_grad and p.ndim == 2]
    other = [p for p in model.parameters() if p.requires_grad and p.ndim != 2]
    return [
        torch.optim.Muon(matrices, adjust_lr_fn="match_rms_adamw", **kwargs),
        torch.optim.AdamW(other, **kwargs),
    ]


def recipe_schedulers(optimizers, epochs=10000):
    """R train.py:528–545. Epoch schedule kept separate from fixed-N project budgeting."""
    final = json.loads(SETTINGS.read_text())["end_lr"]
    return [
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=final)
        for opt in optimizers
    ]
