"""Study adaptation to crash/conf/model. The physical inputs are a function of rest data only."""

from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F
from crashbench.data.schema import PARAM_SCALES
from nemo8.reference import nodal, preset, future_label, standard
from nemo8.models import CrashReference
from nemo8.autoregressive import MultiGraph, mlp, operators
from armadillo.model import Armadillo
from armadillo.adapter import features, transform_route

PARTS = 8
VARIABLES = tuple(PARAM_SCALES) + tuple("gauge_mm_" + str(p + 1) for p in range(PARTS))
GEOMETRY = ("x1/500", "x2/500", "gauge", "layout_A", "layout_B", "layout_C", "layout_D")
LOCAL = 1 + 4 + 1 + 3 + 3 + 3 + PARTS + 4
DIRECT = ("meshgraphnet", "transolver", "figconvunet", "geotransolver")


def vector_names(ex):
    return VARIABLES + (GEOMETRY if ex in ("01", "02") else ())


def common(mesh, params, barrier, kind, free, extra=()):
    """Shell MM, one-hot material and part IDs, clamps, rigid motion class and weld incidence.
    DELIBERATELY no fields, future timestamps, validation stats or case identifiers.
    """
    n = len(mesh.coords)
    assert params.shape == (len(PARAM_SCALES),)
    assert mesh.shells.min() >= 0 and mesh.shells.shape[1] == 4
    assert 1 <= mesh.part_id.min() and mesh.part_id.max() <= PARTS
    assert 1 <= mesh.node_part.min() and mesh.node_part.max() <= PARTS
    corners = mesh.coords[mesh.shells]
    normal = F.normalize(
        torch.linalg.cross(
            corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]
        ),
        dim=1,
    )
    mat = F.one_hot(mesh.material_id.long(), 4).float()
    on_nodes = nodal(
        mesh.shells, torch.cat((mesh.thickness[:, None], mat, normal), 1), n
    )
    joints = mesh.coords.new_zeros((n, 4))
    if mesh.pairs.numel():
        src, dst = torch.cat((mesh.pairs, mesh.pairs.flip(1))).T
        offset = (mesh.coords[dst] - mesh.coords[src]) / 100
        joints.index_add_(
            0, src, torch.cat((torch.ones_like(offset[:, :1]), offset), 1)
        )
    local = torch.cat(
        (
            on_nodes[:, :5],
            barrier[:, None] / 100,
            F.normalize(on_nodes[:, 5:], dim=1),
            F.one_hot(kind.long(), 3).float(),
            free.float(),
            F.one_hot(mesh.node_part.long() - 1, PARTS).float(),
            joints,
        ),
        1,
    )
    part = mesh.part_id.long() - 1
    gauges = params.new_zeros(PARTS).index_add_(0, part, mesh.thickness)
    gauges /= torch.bincount(part, minlength=PARTS).clamp_min(1)
    design = torch.cat((params, gauges, params.new_tensor(extra)))
    if local.shape != (n, LOCAL) or not (
        torch.isfinite(local).all() and torch.isfinite(design).all()
    ):
        raise ValueError("invalid physical features")
    return design, local


def attach(a, ex, geometry):
    mesh = a["mesh"]
    extra = ()
    if ex in ("01", "02"):
        raw = geometry
        if raw["source"] != a["source"] or raw["layout"] not in list("ABCD"):
            raise ValueError("deck identity")
        extra = (
            [v / 500 for v in raw["design"]]
            + [raw["gauge"]]
            + [float(t == raw["layout"]) for t in "ABCD"]
        )
    design, local = common(
        mesh,
        a["params"],
        a["route"]["barrier"],
        a["ar"]["type"],
        a["ar"]["free"],
        extra,
    )
    assert len(design) == len(vector_names(ex))
    assert torch.allclose(local[:, :1], a["thickness"], atol=1e-6)
    return dict(
        a,
        params=design,
        route=dict(a["route"], shared=local),
        ar=dict(a["ar"], design=design, local=local, rest=mesh.coords / 100),
    )


class Direct(nn.Module):
    """NVIDIA crash rollout. Retain the original time label in addition to local design fields."""

    def __init__(self, name, future, n_design, n_local, bounds=None):
        super().__init__()
        self.name, self.horizon, self.n_design, self.n_local = (
            name,
            future,
            n_design,
            n_local,
        )
        self.recipe = preset(name, future)
        if name == "geotransolver":
            from physicsnemo.models.geotransolver import GeoTransolver

            opts = dict(
                self.recipe["kwargs"],
                global_dim=n_design,
                functional_dim=3 + n_local + 1,
            )
            self.net = GeoTransolver(**opts)
        else:
            assert name in DIRECT
            self.net = CrashReference(
                name, future, bounds=bounds, design_channels=n_design + n_local
            )

    def forward(self, x, local, design, frame=None, **graph):
        assert design.shape == (self.n_design,) and local.shape == (
            len(x),
            self.n_local,
        )
        if self.name == "geotransolver":
            clock = x.new_full((len(x), 1), future_label(frame, self.horizon))
            result = self.net(
                local_embedding=torch.cat((x, clock, local), 1)[None],
                local_positions=x[None],
                geometry=x[None],
                global_embedding=design[None, None],
            )[0]
            return x.float() + result.float()
        assert frame is None
        node = torch.cat((local, design.expand(len(x), -1)), 1)
        return self.net(x, design=node, **graph)


class Recurrent(MultiGraph):
    """Pfaff §3.1. Augment the node encoder at every step. Original contact and noise rules."""

    def __init__(self, n_design):
        super().__init__(recipe=dict(preset("meshgraphnet_ar"), checkpoint=True))
        assert not self.plate and not self.kinematic
        width = self.recipe["width"]
        self.node = mlp(self.types + 3 + 3 + LOCAL + n_design, width, width)

    def forward(self, r, stats):
        cur = r["current"]
        contact, mesh, world = operators(
            r["reference"], cur, r["structural"], self.recipe["radius"]
        )
        node_type = F.one_hot(r["type"], self.types).to(cur)
        features = [
            node_type,
            standard(cur - r["previous"], stats["velocity"]),
            r["rest"],
            r["local"],
            r["design"].expand(len(cur), -1),
        ]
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


class SharedCrash(Armadillo):
    """§3.2. Complete condition vector. Project the shared local fields to element tokens.
    Pool over all nodes as well, since the paper decoder only tokenizes deformable parts.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.backbone.tokenizer = SharedTokenizer(self.backbone.tokenizer)
        self.common_projection = nn.Linear(LOCAL + 3, cfg["element_width"], bias=False)
        self.global_projection = nn.Linear(LOCAL + 3, cfg["element_width"], bias=False)

    def forward(self, sample, stats, route, rotation=None, metadata=None):
        mesh = sample.mesh
        route = transform_route(route, rotation)
        selected = route["shell_indices"]
        surface = replace(
            mesh,
            shells=mesh.shells[selected],
            part_id=mesh.part_id[selected],
            material_id=mesh.material_id[selected],
            thickness=mesh.thickness[selected],
        )
        element, node, centers, host = features(surface, route, self.config)
        local = route["shared"]
        if rotation is not None:
            local = local.clone()
            local[:, 6:9] = local[:, 6:9] @ rotation.T
            local[:, -3:] = local[:, -3:] @ rotation.T
        values = torch.cat((mesh.coords / 100, local), 1)
        tokens = self.common_projection(
            values[surface.shells].mean(1)
        ) + self.global_projection(values.mean(0))
        encoded = self.backbone(
            sample, (element, tokens), host, route, metadata, rotation
        )
        _, scale = stats.at(sample.time, rotation)
        prediction = self.decoder(surface, encoded, route, centers, node, scale)
        for field in ("von_mises", "plastic_strain"):
            values = prediction[field]
            prediction[field] = values.new_zeros(len(mesh.shells)).index_copy(
                0, selected, values
            )
        return prediction


class SharedTokenizer(nn.Module):
    """§3.2 Appendix A.2. Preserve original patch order, padded slots and learned projection."""

    def __init__(self, original):
        super().__init__()
        self.capacity = original.capacity
        self.embed = original.embed
        self.project = original.project

    def forward(self, features, route):
        element, local = features
        embedded = self.embed(element) + local
        count = len(route["patch_part"])
        slots = embedded.new_zeros(count * self.capacity, embedded.size(-1))
        return self.project(
            slots.index_copy(0, route["slots"], embedded).view(count, -1)
        )
