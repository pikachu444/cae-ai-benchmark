"""E02 physical and coverage checks using only the signed train/val IDs."""

import json, math
import numpy as np
from scipy.spatial import ConvexHull
import torch
from context import V, rows, sha, rd, record, dump, now, table
from crashbench.data.schema import MATERIALS, PARAM_SCALES
from replay35 import evidence, ROOT, OUT, C
from dynamic10 import load_case
from shared16 import attach
from injection29 import feature

NAMES = ("angle", "friction", "thickness")


def coverage(train, query):
    center = train.mean(0)
    std = train.std(0)
    assert (std > 0).all()
    base = (train - center) / std
    q = (query - center) / std
    planes = ConvexHull(base).equations
    dist = np.linalg.norm(base - q, axis=1)
    return dict(
        outside=[
            k
            for k, a, b, c in zip(NAMES, train.min(0), query, train.max(0))
            if not a <= b <= c
        ],
        inside_hull=bool((planes[:, :-1] @ q + planes[:, -1] <= 1e-8).all()),
        nn=int(dist.argmin()),
        nearest_z=float(min(dist)),
    )


def geometry(mesh, params):
    body = mesh.node_part == 1
    tube, platen = mesh.coords[body].double(), mesh.coords[~body].double()
    assert torch.isfinite(mesh.coords).all() and set(mesh.node_part.tolist()) == {1, 2}
    assert set(mesh.part_id.tolist()) == {1, 2}
    assert (mesh.node_part[mesh.shells] == mesh.part_id[:, None]).all()
    assert params["material"] == "DP590" and params["wall_friction"] == 0
    for part, mat, t in [
        (1, params["material"], params["thickness"]),
        (2, "MAT_RIGID", 1.0),
    ]:
        select = mesh.part_id == part
        assert (mesh.material_id[select] == MATERIALS[mat]).all()
        assert (mesh.thickness[select] - t).abs().max() < 1e-5
    assert tube[:, 2].min() == 0 and tube[:, 2].max() == 200
    # Independent check of Model.platen. The plate normal offset includes the half gauges and gap.
    a = math.radians(params["angle"])
    err = (
        (platen[:, 2] - 200) * math.cos(a)
        - (platen[:, 0] + 30) * math.sin(a)
        - (1 + params["thickness"]) / 2
        - 0.25
    )
    return (
        body,
        float((torch.linalg.norm(tube[:, :2], dim=1) - 30).abs().max()),
        float(err.abs().max()),
    )


def audit():
    torch.set_num_threads(1)
    app, m = evidence()
    ids = m["train"] + m["val"]
    index = V / "out/review10/raw/index.csv"
    source = {r["run_id"]: r for r in rows(index) if r["run_id"] in ids}
    assert len(source) == len(ids)
    d = torch.load(ROOT / "E02.pt", map_location="cpu", weights_only=True)
    assert m["train"] == d["train"] and m["val"] == d["val"]
    profile = app["selection29"]["profiles"]["E02"]
    assert profile["train_ids"] == d["train"] and profile["n"] == len(d["train"])
    design = {i: json.loads(source[i]["params"]) for i in ids}
    vec = {k: np.array([v[n] for n in NAMES]) for k, v in design.items()}
    train = np.stack([vec[i] for i in d["train"]])
    result = {}
    series = {}
    features = []
    for rid in ids:
        row, par = source[rid], design[rid]
        assert (
            row["termination"] == "normal"
            and row["negative_volume"] == "False"
            and row["qc"] == "full_v2"
        )
        assert row["split"] == ("train" if rid in d["train"] else "val")
        a = load_case(ROOT, rid)
        mesh = a["mesh"]
        body, radius, wall = geometry(mesh, par)
        assert torch.equal(body, a["ar"]["body"])
        if rid == ids[0]:
            tube = mesh.coords[body].clone()
            connectivity = mesh.shells[mesh.part_id == 1].clone()
        assert torch.equal(mesh.coords[body], tube) and torch.equal(
            mesh.shells[mesh.part_id == 1], connectivity
        )
        # pack10.geometry uses the median mesh-edge length and AR radius.
        assert float(a["ar"]["scale"]) > 0 and torch.equal(
            a["ar"]["reference"], mesh.coords / a["ar"]["scale"]
        )
        assert radius < 0.002 and wall < 0.002
        clock = a["time"]
        u = a["targets"]["displacement"]
        steps = len(clock) - 1
        assert (
            len(u) == len(clock)
            and steps == d["lengths"][rid]
            and torch.isfinite(u).all()
        )
        assert u[0].abs().max() == 0 and bool((clock.diff() > 0).all())
        drift = float((clock - torch.arange(len(clock)) * 0.5).abs().max())
        assert drift < 0.01
        cutoff = rid in d["cutoffs_ms"]
        if cutoff:
            assert row["tags"] == "wall_ke_stop" and d["cutoffs_ms"][rid] == float(
                row["t_ke_1pct"]
            )
            assert (
                0 <= float(row["t_ke_1pct"]) - float(clock[-1]) <= 0.51
                and 0 <= float(row["wall_ke_fraction"]) <= 0.01
            )
        else:
            assert steps == round(par["end_time"] * 2)
        raw = attach(a, "E02", None)["params"]
        for idx, name in enumerate(PARAM_SCALES):
            if name in par:
                assert abs(float(raw[idx]) * PARAM_SCALES[name] - par[name]) < 1e-5
        assert abs(float(raw[19]) - par["thickness"]) < 1e-4
        z = feature(raw, profile)
        if rid in d["train"]:
            features.append(raw.double())
        assert torch.isfinite(z).all()
        v = u[4::4, body].double()
        assert len(v) >= 3
        series[rid] = v
        top = tube[:, 2] == 200
        rim = v[:, top].mean(1)
        record_row = dict(
            id=rid,
            split=row["split"],
            **{f: par[f] for f in NAMES},
            radius_err_mm=radius,
            wall_err_mm=wall,
            clock_err_ms=drift,
            cutoff=cutoff,
            raw_last_ms=float(clock[-1]),
            frames=len(v),
            last_ms=2 * len(v),
            ref_rms_mm=float(v.square().mean().sqrt()),
            max_z=float(z.abs().max()),
            rim6_x=float(rim[2, 0]),
            rim6_z=float(rim[2, 2]),
            last_rim_x=float(rim[-1, 0]),
            last_rim_z=float(rim[-1, 2]),
        )
        if rid in d["val"]:
            c = coverage(train, vec[rid])
            nn = d["train"][c.pop("nn")]
            c["outside"] = ",".join(c["outside"])
            record_row.update(**c, closest=nn)
        result[rid] = record_row
    f = torch.stack(features)
    assert torch.allclose(
        f.mean(0), torch.tensor(profile["center"], dtype=f.dtype), rtol=1e-6, atol=1e-6
    )
    for rid in d["val"]:
        item = result[rid]
        near = item["closest"]
        # Compare neighbors at their shared physical times only, never pad endpoints.
        n = min(len(series[near]), len(series[rid]))
        ref = series[rid][:n]
        item.update(
            shared_ms=n * 2,
            nn_field_pct=float((series[near][:n] - ref).norm() / ref.norm() * 100),
        )
    return list(result.values())


if __name__ == "__main__":
    data = audit()
    out = OUT / "inputs"
    record(
        out, dict(app=sha(C / "application.json"), case="E02", split=["train", "val"])
    )
    table(out / "details.csv", data)
    dump(
        out / "verified.json",
        dict(
            at=now(),
            cases=sha(out / "details.csv"),
            n=len(data),
            limits={
                n: [
                    min(r[n] for r in data if r["split"] == "train"),
                    max(r[n] for r in data if r["split"] == "train"),
                ]
                for n in NAMES
            },
        ),
    )
