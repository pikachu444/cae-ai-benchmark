"""The corrected objective ignores the impactor. Small synthetic designs, no FE data."""

import pytest
import torch

pytest.importorskip("physicsnemo")

from crashbench.data.schema import PARAM_SCALES
from shell36 import Shell36

STEPS = 20


def plate(n, z, first):
    x, y = torch.meshgrid(torch.arange(n) * 10.0, torch.arange(n) * 10.0, indexing="ij")
    xyz = torch.stack((x.ravel(), y.ravel(), torch.full((n * n,), z)), 1)
    a = torch.arange(n * n).view(n, n)
    quads = torch.stack((a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]), -1).reshape(-1, 4)
    return xyz, quads + first


@pytest.fixture
def root(tmp_path):
    from armadillo.config import load
    from armadillo.adapter import prepare
    from crashbench.data.schema import Mesh
    from nemo8.reference import mesh_edges, moments, nodal, relative, standard

    names = {"train": ["a", "b"], "val": ["c"]}
    traces, adjacency, coords = [], None, None
    for k, rid in enumerate(names["train"] + names["val"]):
        body, q1 = plate(6, 0.0, 0)
        tool, q2 = plate(6, 5.0, len(body))
        xyz, quads = torch.cat((body, tool)), torch.cat((q1, q2))
        part = torch.cat((torch.ones(len(q1)), torch.full((len(q2),), 2.0))).long()
        node_part = torch.cat((torch.ones(len(body)), torch.full((len(tool),), 2.0))).long()
        thickness = torch.full((len(quads),), 1.0 + k)
        pairs = torch.zeros((0, 2), dtype=torch.long)
        material = torch.where(part == 2, 3, 1)
        mesh = Mesh(xyz, quads, part, thickness, node_part, material, pairs, pairs, rid)
        time = torch.arange(STEPS + 1) * 0.5
        u = torch.zeros(STEPS + 1, len(xyz), 3)
        u[:, : len(body), 2] = -(1 + k) * time[:, None] / 10
        u[:, len(body) :, 2] = -50 * time[:, None]
        inside = node_part == 1
        free = torch.ones(len(xyz), 3, dtype=torch.bool)
        adjacency = mesh_edges(quads, len(xyz))
        kind = torch.where(inside, 0, 2)
        torch.save(
            {
                "mesh": vars(mesh),
                "params": torch.full((len(PARAM_SCALES),), 0.1 * k),
                "time": time,
                "targets": {"displacement": u},
                "ar": {"type": kind, "free": free, "body": inside},
                "adj": adjacency,
                "thickness": nodal(quads, thickness, len(xyz)),
                "route": prepare(mesh, load()),
            },
            tmp_path / f"{rid}.pt",
        )
        coords = xyz
        if rid in names["train"]:
            traces.append(u + xyz)
    position = moments(traces, "train")
    edge = moments([relative(standard(coords, position), adjacency)] * 2, "train")
    torch.save(
        {
            **names,
            "horizon": STEPS,
            "stats": {"position": position, "edge": edge},
            "calibration": {},
            "bounds": {"aabb_min": [-3.0] * 3, "aabb_max": [3.0] * 3},
        },
        tmp_path / "E03.pt",
    )
    return tmp_path


def trainer(root, name="transolver"):
    spec = dict(
        model=name, ex="E03", rate=1e-4, role="pilot", updates=800, batch=1, seed=41, track="p1_dynamic"
    )
    return Shell36(root, spec, "cpu", {})


def test_objective_does_not_see_the_impactor(root):
    trial = trainer(root)
    first = trial.update(1)
    for rid in ("a", "b"):
        case = torch.load(root / f"{rid}.pt", weights_only=True)
        case["targets"]["displacement"][:, ~case["ar"]["body"]] *= 3
        torch.save(case, root / f"{rid}.pt")
    assert trainer(root).update(1) == first


def test_scale_follows_the_deformable_part(root):
    original = torch.load(root / "E03.pt", weights_only=True)["stats"]["position"][1]
    # The plate moves a few mm, the impactor 500 mm.
    assert trainer(root).stats["position"][1][2] < original[2] / 20


@pytest.mark.parametrize("name", ["transolver", "meshgraphnet", "figconvunet", "geotransolver"])
def test_half_millisecond_output(root, name):
    trial = trainer(root, name)
    trial.update(1)
    prediction, truth, body = trial.field_fine("c", lambda: None)
    assert prediction.shape == truth.shape == (STEPS, len(body), 3)
    assert prediction.isfinite().all()
