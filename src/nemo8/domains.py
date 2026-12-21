"""Domain-specific references and explicit adaptations, separate from the four timed R backbones."""

import torch
from torch import nn
from .reference import preset, moments, standard, physical, relative, valid_dofs, loss
from .models import physicsnemo_scatter, fix_fig_axes


class WuSlices(nn.Module):
    """Wu et al. Transolver §3.2. Car code uses unclipped learned temperature and 1e-5."""

    def __init__(self, width, heads, slices):
        super().__init__()
        self.heads = heads
        c = width // heads
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.assign = nn.Linear(width, width)
        self.content = nn.Linear(width, width)
        self.slice = nn.Linear(c, slices)
        self.qkv = nn.Linear(c, 3 * c, bias=False)
        self.combine = nn.Linear(width, width)

    def forward(self, x):
        b, n, c = x.shape

        def split(y):
            return y.reshape(b, n, self.heads, -1).transpose(1, 2)

        weights = (self.slice(split(self.assign(x))) / self.temperature).softmax(-1)
        tokens = weights.transpose(-1, -2) @ split(self.content(x))
        q, k, v = self.qkv(tokens / (weights.sum(-2).unsqueeze(-1) + 1e-5)).chunk(3, -1)
        mixer = (q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1)
        return self.combine((weights @ (mixer @ v)).transpose(1, 2).reshape(b, n, c))


class WuCar(nn.Module):
    """Car-Design-ShapeNetCar main.py:38–44. Reference only. No CFD cases added to the CAE plan."""

    def __init__(self):
        super().__init__()
        cfg = preset("wu_car")["kwargs"]
        w = cfg["n_hidden"]

        def projection(input_size):
            return nn.Sequential(nn.Linear(input_size, 2 * w), nn.GELU(), nn.Linear(2 * w, w))

        self.initial = projection(7)
        self.placeholder = nn.Parameter(torch.rand(w) / w)
        self.blocks = nn.ModuleList(
            nn.ModuleList(
                [
                    nn.LayerNorm(w),
                    WuSlices(w, cfg["n_head"], cfg["slice_num"]),
                    nn.LayerNorm(w),
                    projection(w),
                ]
            )
            for _ in range(cfg["n_layers"])
        )
        self.output = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 4))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, xyz_sdf_normal):
        if xyz_sdf_normal.ndim != 2 or xyz_sdf_normal.size(1) != 7:
            raise ValueError("Car needs XYZ, SDF and surface normals")
        h = self.initial(xyz_sdf_normal[None]) + self.placeholder
        for norm, attention, norm_ff, ff in self.blocks:
            h = h + attention(norm(h))
            h = h + ff(norm_ff(h))
        return self.output(h[0])


def car_optimizer(model, n_train, batch=1, epochs=200, lr=0.001):
    """Wu train.py:77–92. Kept as an independent reference, never dispatched for FE data."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    return opt, torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=(n_train // batch + 1) * epochs, final_div_factor=1000.0
    )


def point_scaler(cases, split):
    """Wu dataset.py 232–259. Pooled training points, one mean and population standard deviation per field."""
    if split != "train" or not cases:
        raise ValueError("training data required")
    values = torch.cat(cases)
    return values.mean(0), values.std(0, correction=0)


def fig_drivaer():
    """NVIDIA DrivAerNet CFD shape preset. Coordinate-fusion correction is retained."""
    from physicsnemo.models.figconvnet import FIGConvUNet

    cfg = preset("fig_drivaer")["kwargs"]
    cfg["resolution_memory_format_pairs"] = [
        (k, tuple(v)) for k, v in cfg["resolution_memory_format_pairs"]
    ]
    return fix_fig_axes(FIGConvUNet(**cfg))


def geo_biw():
    """R biw_yaris_geotransolver_oneshot.yaml:72–76, adjusted from the six-layer geometry recipe."""
    from physicsnemo.models.geotransolver import GeoTransolver

    cfg = preset("geotransolver")["kwargs"]
    return GeoTransolver(**dict(cfg, n_layers=5, out_dim=75))


def biw_positions(net, normalized_xyz, normalized_thickness):
    points = normalized_xyz[None]
    raw = net(
        local_embedding=torch.cat([normalized_xyz, normalized_thickness], 1)[None],
        geometry=points,
        local_positions=points,
    )
    return normalized_xyz[:, None].float() + raw.reshape(len(normalized_xyz), 25, 3).float()


def geo_ratio(predicted, reference):
    """Adams §A.3 Eq.15. Input one displacement field per case. No substitution of final project metrics."""
    if not predicted or len(predicted) != len(reference):
        raise ValueError("missing designs")
    total = 0.0
    denominator = 0.0
    for pred, truth in zip(predicted, reference, strict=True):
        if pred.shape != truth.shape:
            raise ValueError("field mismatch")
        total += (pred - truth).norm()
        denominator += truth.norm()
    if denominator <= 0:
        raise ValueError("zero displacement")
    return total / denominator


def crash_rollout_loss(positions, truth, stats, method="nvidia"):
    """Nabian Eq.19 sum or R train.py mean, future positions only. No detach along a rollout."""
    if positions.shape != truth.shape or positions.ndim != 3 or positions.size(-1) != 3:
        raise ValueError("position series")
    if method not in ("nvidia", "nabian_sum"):
        raise ValueError("loss variant")
    err = standard(positions, stats) - standard(truth, stats)
    return err.square().mean() if method == "nvidia" else err.square().sum()


def static_edges(tets, count):
    """Adaptation for C3D10. Twelve half-edges via midside nodes, no false quadrilateral ring."""
    pairs = [
        (a, b)
        for i, (p, q) in enumerate(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)), 4)
        for a, b in ((p, i), (i, q))
    ]
    if tets.ndim != 2 or tets.size(1) != 10 or tets.min() < 0 or tets.max() >= count:
        raise ValueError("C3D10 required")
    both = tets[:, tets.new_tensor(pairs)].reshape(-1, 2)
    return (
        torch.cat([both, both.flip(1), torch.arange(count, device=tets.device).repeat(2, 1).T], 0)
        .unique(dim=0)
        .T.contiguous()
    )


class StaticMGN(nn.Module):
    """Project adaptation: C3D10 direct equilibrium displacement. No time variable, fabricated shell or pressure."""

    def __init__(self, features):
        super().__init__()
        cfg = preset("meshgraphnet")["kwargs"]
        with physicsnemo_scatter():
            from physicsnemo.models.meshgraphnet import MeshGraphNet

            self.net = MeshGraphNet(**dict(cfg, input_dim_nodes=3 + features + 3, output_dim=3))

    def forward(self, x, features, fixed, edges, edge_stats):
        from torch_geometric.data import Data

        attr = standard(relative(x, edges), edge_stats)
        return self.net(
            node_features=torch.cat([x, features, fixed.to(x)], 1),
            edge_features=attr,
            graph=Data(edge_index=edges, num_nodes=len(x)),
        )

    @staticmethod
    def objective(z_pred, truth, stats, solid, fixed):
        return loss(z_pred, standard(truth, stats), free=valid_dofs(solid, fixed))

    @staticmethod
    def decode(z_pred, stats, fixed, prescribed):
        return torch.where(fixed, prescribed, physical(z_pred, stats))


def static_stats(displacements, solid, fixed, split):
    """Per-component statistics on free, solid DOFs. Feature scaling is fitted on training designs separately."""
    if split != "train" or not displacements:
        raise ValueError("training only")
    mask = [valid_dofs(s, f) for s, f in zip(solid, fixed, strict=True)]
    groups = [
        torch.cat([y[:, j][m[:, j]] for y, m in zip(displacements, mask, strict=True)]) for j in range(3)
    ]
    if any(x.numel() == 0 for x in groups):
        raise ValueError("missing component")
    return torch.stack([x.mean() for x in groups]), torch.stack(
        [x.var(correction=0).add(1e-8).sqrt() for x in groups]
    )
