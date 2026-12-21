"""Train/val only. Geometry-only C3D10 reduction, full field labels in original CalculiX order."""

from context import V, REP, COMP, rd, rows, now, sha, record, dump, table
from crashtral.armadillo.mixed import MixedMesh
from crashtral.armadillo.geometry import routing
from crashtral.armadillo.adapter import deformable_route
from solid10 import solid_config, adj, lift
from grid9 import train_bounds
from pack10 import Sums
from nemo8.reference import standard, relative
import numpy as np
import torch, sys, zarr

B = V.parents[1] / "Phase02/geometry_v2"
base = {
    "E8": COMP / "work/stores/E8_chip_package_warpage",
    "E9": V / "out/E9_new_reference/stores/E9_housing_press",
}
groups = {"E8": "thermal", "E9": "housing", "09": "phone"}
ORDER = np.array([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])


def collapse(tets, n):
    if tets.ndim != 2 or tets.shape[1] != 10 or tets.min() < 0 or tets.max() >= n:
        raise ValueError("C3D10 indexing")
    nodes, inv = np.unique(tets[:, :4], return_inverse=True)
    inv = inv.reshape(-1, 4)
    use = np.full((n, 2), -1, dtype=np.int64)
    use[nodes] = np.arange(len(nodes))[:, None]
    edges = np.sort(inv[:, ORDER], axis=-1)
    use[tets[:, 4:]] = edges
    if (
        np.any(use < 0)
        or not np.array_equal(use[tets[:, 4:]], edges)
        or not np.array_equal(use[nodes, 0], np.arange(len(nodes)))
        or not np.all(use[nodes, 0] == use[nodes, 1])
    ):
        raise ValueError("orphan or conflicting C3D10 midpoint")
    mid = use[use[:, 0] != use[:, 1]]
    if len(np.unique(mid, axis=0)) != len(mid):
        raise ValueError("duplicate midpoint")
    return [torch.tensor(v, dtype=torch.long) for v in (nodes, inv, use, mid)]


def make(rid, x, t, part, p, u, names):
    x, u = torch.tensor(x, dtype=torch.float), torch.tensor(u, dtype=torch.float)
    nodes, conn, indices, edges = collapse(t, len(x))
    if u.shape != x.shape or not u.isfinite().all() or not u.square().sum() > 0:
        raise ValueError(rid)
    mat = torch.tensor(np.ravel(part), dtype=torch.long)
    if len(mat) != len(conn) or mat.min() < 0 or mat.max() > 3:
        raise ValueError("material")
    material = torch.zeros(len(nodes), 4).index_add_(
        0,
        conn.flatten(),
        torch.nn.functional.one_hot(mat, 4).float().repeat_interleave(4, 0),
    )
    material /= material.sum(-1, keepdim=True)
    mesh = MixedMesh(
        coords=x[nodes],
        shells=torch.nn.functional.pad(conn, (0, 4), value=-1),
        part_id=mat + 1,
        thickness=torch.zeros(len(conn)),
        node_part=material.argmax(-1) + 1,
        material_id=mat,
        pairs=torch.empty(0, 2, dtype=torch.long),
        parts=mat.unique() + 1,
        key=rid,
        solid=torch.ones(len(conn), dtype=torch.bool),
    )
    cfg = solid_config("lite-5M", names)
    route = deformable_route(mesh, routing(mesh, cfg), cfg)
    route["edge_pairs"] = edges
    return dict(
        mesh=vars(mesh),
        route=route,
        parameters=torch.tensor(p, dtype=torch.double),
        u=u,
        corners=nodes,
        lift=indices,
        material=material,
        geometry_lift_mm=float((lift(x[nodes], indices) - x).abs().max()),
        interpolation_rel_pct=float(
            100 * (lift(u[nodes], indices) - u).norm() / u.norm()
        ),
    )


def prepare(ex):
    if ex in base:
        p = base[ex]
        meta = rd(p / "index.json")
        if ex == "E9":
            assert meta["version"] == "E9_nlgeom_h160"
        names = [r["name"] for r in meta["params"]]
        a = rd(REP / (ex + ".json"))["split"]
        ids = {k: a[k] for k in ("train", "val")}
        # The FE database calls all 200 calibration rows train. The frozen report partitions them.
        assert [len(v) for v in ids.values()] == [180, 20]
        assert len(set(sum(a.values(), []))) == 240
        assert set(ids["train"] + ids["val"]) == {
            r["run_id"] for r in meta["runs"] if r["split"] == "train"
        }
        assert set(a["test"]) == {
            r["run_id"] for r in meta["runs"] if r["split"] == "test"
        }
        if ex == "E8":
            assert rd(REP / "E8.json")["index_sha256"] == sha(p / "index.json")

        def case(rid):
            f = zarr.open_group(str(p / (rid + ".zarr")), mode="r")
            pars = [f["params"].attrs[k] for k in names]
            u = f["fields/displacement"][0]
            if ex == "E9":
                q = V / "out/E9_nlgeom_h160" / rid
                check = rd(q / "verified.json")
                assert check["sha"] == sha(q / "u.npz") and rid in ids[check["split"]]
                np.testing.assert_allclose(u, np.load(q / "u.npz")["u"], atol=1e-7)
            return make(
                rid,
                f["mesh/coords"][:],
                f["mesh/tets"][:],
                f["mesh/elem_part"][:].astype(int) - 1,
                pars,
                u,
                names,
            )

        return V / "out/review10" / groups[ex], ids, names, case, sha(p / "index.json")
    if ex != "09":
        raise ValueError(ex)
    names = ["x", "y", "layout_B"]
    cfg = {
        r["key"]: r
        for r in rows(B / "conf/split.csv")
        if r["case"] == "09" and r["split"] in ("train", "val")
    }
    ids = {
        k: [rid for rid, r in cfg.items() if r["split"] == k] for k in ("train", "val")
    }
    assert [len(v) for v in ids.values()] == [32, 8]

    def case(rid):
        r = cfg[rid]
        check = {x["key"]: x for x in rows(B / "out/phone10/checked.csv")}[rid]
        p = B / check["path"]
        assert (
            check["disp"] == sha(p / "u.npz")
            and check["deck"] == sha(p / "fe.inp")
            and check["split"] == r["split"]
        )
        d = np.load(p / "mesh.npz")
        chunks = [d[k] for k in ("PANEL", "PAD", "FRAME", "BUSH")]
        part = np.concatenate(
            [np.full(len(chunk), j) for j, chunk in enumerate(chunks)]
        )
        assert r["layout"] in ("A", "B")
        return make(
            rid,
            d["xyz"],
            np.concatenate(chunks) - 1,
            part,
            [float(r["x"]), float(r["y"]), float(r["layout"] == "B")],
            np.load(p / "u.npz")["u"],
            names,
        )

    return B / "out/neural10/phone", ids, names, case, sha(B / "conf/split.csv")


def save(p, d):
    temp = p.with_suffix(".partial")
    torch.save(d, temp)
    if p.exists():
        raise FileExistsError(p)
    temp.replace(p)


def pack(ex):
    out, ids, names, case, source = prepare(ex)
    assert not set(ids["train"]) & set(ids["val"])
    cfg = dict(
        ex=ex,
        params=names,
        split=ids,
        index=source,
        policy=sha(V / "conf/decision_v10.json"),
        packing=sha(__file__),
        grid="train margin 5%",
        ccx="C3D10",
    )
    if (out / "run.json").exists():
        assert rd(out / "run.json")["config"] == cfg
    else:
        record(out, cfg)
    sums = Sums()
    positions = []
    audit = []
    for split, designs in ids.items():
        for rid in designs:
            path = out / (rid + ".pt")
            if not path.exists():
                save(path, case(rid))
            a = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            x = a["mesh"]["coords"]
            if split == "train":
                sums.add("position", x)
                sums.add("params", a["parameters"][None])
                sums.add("u", a["u"])
                positions.append(x)
            audit.append(
                dict(
                    id=rid,
                    split=split,
                    corner=len(x),
                    nodes=len(a["u"]),
                    interp_pct=a["interpolation_rel_pct"],
                    mesh_diff_mm=a["geometry_lift_mm"],
                )
            )
            if len(audit) % 5 == 1:
                print(now(), audit[-1], flush=True)
    table(out / "lift.csv", audit)
    pos = sums.get("position")
    coords = [standard(x, pos) for x in positions]
    for rid, x in zip(ids["train"], coords, strict=True):
        a = torch.load(
            out / (rid + ".pt"), map_location="cpu", weights_only=True, mmap=True
        )
        sums.add("edge", relative(x, adj(a["route"]["edge_pairs"], len(x))))
    stats = {k: sums.get(k) for k in ("position", "u", "edge", "params")}
    # Use raw units for microstrain/temperature inputs. E8 CTE is of order 1e-5.
    pars = torch.stack(
        [
            torch.load(out / (r + ".pt"), mmap=True, weights_only=True)["parameters"]
            for r in ids["train"]
        ]
    )
    stats["params"] = (
        pars.mean(0).float(),
        pars.std(0, correction=0).clamp_min(1e-10).float(),
    )
    mean, scale = stats["u"]
    norm = dict(mu=mean[None], s=scale.square().mean().sqrt()[None], eps=None, vm=None)
    info = dict(**ids, params=names, bounds=train_bounds(coords, "train"))
    save(out / (ex + ".pt"), dict(**info, stats=stats, norm=norm))
    dump(out / (ex + ".json"), info)
    manifest = {p.name: sha(p) for p in sorted(out.glob("*.pt"))}
    assert len(manifest) == len(audit) + 1
    dump(out / "ready.json", manifest)
    print(now(), ex, "ready", flush=True)


if __name__ == "__main__":
    for ex in sys.argv[1:]:
        pack(ex)
