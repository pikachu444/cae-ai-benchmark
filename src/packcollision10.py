"""Train/val Phase02 decks and recovered H3D fields. Geometry can be checked before field arrival."""

import io, sys
import numpy as np
import torch
from model_deps import root as model_root
from context import V, sha, rd, rows, commit, dump, record, now
from pack10 import (
    geometry,
    Sums,
    CONFIG,
    operators,
    targets,
    pair,
    mesh_edges,
    nodal,
    standard,
    relative,
    prepare,
    deformable_route,
)
from crashbench.data.schema import Mesh, PARAM_SCALES
from grid9 import train_bounds

B = V.parents[1] / "Phase02/geometry_v2"
R = B / "out/neural10"
SPLIT = B / "conf/split.csv"
FIELD = B / "out/field10"
GROUP = {"01": "side", "02": "beam"}


def save(f, item):
    if f.exists():
        raise FileExistsError(f)
    temp = f.with_suffix(".partial")
    torch.save(item, temp)
    temp.replace(f)


def deck(rid, ex):
    p = B / "out/decks" / rid / (rid + ".k")
    data = rd(p.with_suffix(".json"))
    spec = data["params"]
    assert (
        data["example"] == "P2_" + ex
        and spec["velocity"] == 10
        and spec["end_time"] == 60.05
    )
    text = p.read_text()

    def read(header):
        return np.loadtxt(io.StringIO(text.split("*" + header + "\n")[1].split("*")[0]))

    nodes = read("NODE")
    assert np.array_equal(nodes[:, 0], np.arange(1, data["nodes"] + 1))
    el = read("ELEMENT_SHELL").astype(np.int64)
    assert np.array_equal(el[:, 1], data["part_id"])
    pid = torch.tensor(el[:, 1])
    shell = torch.tensor(el[:, 2:6] - 1)
    assert shell.min() >= 0 and len(torch.unique(shell)) == len(nodes)
    xyz = torch.tensor(nodes[:, 1:4], dtype=torch.float)
    parts = torch.zeros(len(xyz), dtype=torch.long)
    parts[shell] = pid[:, None]
    assert set(parts.tolist()) == set(data["part_ids"])
    sets = {
        int(t.split()[0]): [int(i) - 1 for i in t.split()[1:] if int(i) > 0]
        for t in (v.split("*")[0] for v in text.split("*SET_NODE_LIST\n")[1:])
    }
    fixed = torch.tensor(sets[1], dtype=torch.long)
    assert sets[2] == torch.where(parts == 2)[0].tolist()
    assert read("BOUNDARY_SPC_SET").tolist() == [1, 0, 1, 1, 1, 1, 1, 1]
    assert [
        float(i) for i in text.split("*INITIAL_VELOCITY\n")[1].split("*")[0].split()
    ] == [2, 0, 0, -10]
    assert {p["material"] for p in data["parts"]} == {"DP590", "MAT_RIGID"}
    pairs = (
        torch.tensor(
            [c["nodes"] for c in data["connectors"]], dtype=torch.long
        ).reshape(-1, 2)
        - 1
    )
    mat = torch.where(pid == 2, 3, 1)
    mesh = Mesh(
        coords=xyz,
        shells=shell,
        part_id=pid,
        material_id=mat,
        thickness=torch.tensor(data["thickness"], dtype=torch.float),
        node_part=parts,
        pairs=pairs,
        parts=pid.unique(),
        key=rid,
    )
    route = deformable_route(mesh, prepare(mesh, CONFIG), CONFIG)
    params = torch.tensor(
        [spec.get(k, 0.0) / scale for k, scale in PARAM_SCALES.items()],
        dtype=torch.float,
    )
    params[list(PARAM_SCALES).index("barrier_distance")] = (
        route["barrier"][parts != 2].min() / PARAM_SCALES["barrier_distance"]
    )
    g = geometry(mesh, params, fixed)
    assert torch.equal(g["moving"], parts == 2)
    return dict(
        mesh=vars(mesh),
        params=params,
        route=route,
        ar=g,
        adj=mesh_edges(shell, len(nodes), welds=pairs),
        thickness=nodal(shell, mesh.thickness, len(nodes)),
        source=sha(p),
    )


def build(ex, only):
    group = GROUP[ex]
    out = R / group
    ds = [r for r in rows(SPLIT) if r["case"] == ex and r["split"] in ("train", "val")]
    ids = {k: [r["key"] for r in ds if r["split"] == k] for k in ("train", "val")}
    assert len(set(ids["train"] + ids["val"])) == 40 and len(ids["train"]) == 32
    cache = R / ("decks" + ex)
    cfg = dict(
        split=sha(SPLIT),
        keys=ids,
        processor=sha(__file__),
        policy=sha(V / "conf/decision_v10.json"),
        armadillo=sha(model_root("crashtral") / "armadillo.json"),
        phase2=commit(B),
    )
    if not (cache / "run.json").exists():
        record(cache, cfg)
    else:
        old = rd(cache / "run.json")["config"]
        assert (
            old["keys"] == ids
            and old["split"] == sha(SPLIT)
            and old["processor"] == sha(__file__)
        )
    for rid in ids["train"] + ids["val"]:
        path = cache / (rid + ".pt")
        if not path.exists():
            save(path, deck(rid, ex))
            print(now(), rid, "geometry", flush=True)
    if only:
        return
    if not (out / "run.json").exists():
        record(out, cfg)
    sums = Sums()
    points = []
    totals = torch.zeros(121, 5, dtype=torch.float64)
    for split in ("train", "val"):
        for rid in ids[split]:
            raw = FIELD / (rid + ".npz")
            proof = rd(raw.with_suffix(".json"))
            assert proof["sha"] == sha(raw) and proof["k"] == rid
            a = torch.load(cache / (rid + ".pt"), weights_only=True)
            assert proof["deck"] == a["source"]
            saved = np.load(raw)
            u = torch.tensor(saved["displacement"], dtype=torch.float)
            xyz = a["mesh"]["coords"]
            g = a["ar"]
            assert u.shape == (121, len(xyz), 3) and u.isfinite().all()
            assert u[:, ~g["free"]].abs().max() < 0.001
            ts = torch.tensor(saved["ts"], dtype=torch.float)
            assert torch.equal(ts, torch.arange(121) * 0.5)
            if split == "train":
                body = u[:, g["body"]].double()
                totals[:, 0] += body.shape[1]
                totals[:, 1:4] += body.sum(1)
                totals[:, 4] += body.square().sum((1, 2))
                sums.add("position", u + xyz)
                sums.add("thickness", a["thickness"])
                points.append((xyz, a["adj"]))
                for j in range(30):
                    r = pair(g, u, j)
                    _, mesh, world = operators(
                        g["reference"], r["current"], g["structural"], 0.05
                    )
                    sums.add("mesh", mesh, True)
                    sums.add("world", world, True)
                    sums.add("velocity", r["current"] - r["previous"], True)
                    sums.add(
                        "output",
                        targets(r["previous"], r["current"], r["future"])[g["normal"]],
                        True,
                    )
            path = out / (rid + ".pt")
            if not path.exists():
                save(
                    path,
                    dict(
                        a, time=ts, targets={"displacement": u}, evidence=proof["sha"]
                    ),
                )
            print(now(), rid, "fields", flush=True)
    pos = sums.get("position")
    coords = [standard(x, pos) for x, e in points]
    for x, (_, e) in zip(coords, points, strict=True):
        sums.add("edge", relative(x, e))
    mean = totals[:, 1:4] / totals[:, :1]
    scale = (
        ((totals[:, 4] / totals[:, 0] - mean.square().sum(-1)) / 3)
        .clamp_min(1e-16)
        .sqrt()
    )
    info = dict(
        **ids,
        horizon=120,
        fields=["displacement"],
        bounds=train_bounds(coords, "train"),
    )
    save(
        out / (ex + ".pt"),
        dict(
            **info,
            norm=dict(
                mu=mean.float(), s=scale.float(), eps=torch.empty(0), vm=torch.empty(0)
            ),
            stats={k: sums.get(k) for k in ("position", "thickness", "edge")},
            calibration={
                k: sums.get(k) for k in ("mesh", "world", "velocity", "output")
            },
        ),
    )
    dump(out / (ex + ".json"), info)
    files = {p.name: sha(p) for p in out.glob("*.pt")}
    assert len(files) == 41
    dump(out / "ready.json", files)


if __name__ == "__main__":
    for ex in sys.argv[2:]:
        build(ex, sys.argv[1] == "decks")
