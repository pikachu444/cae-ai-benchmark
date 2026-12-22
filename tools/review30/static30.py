"""Audit static operator compatibility on training data. Never import the old scoring entry point."""

import sys, time
import numpy as np
import zarr
from context import V, H, COMP, REP, rd, sha, record, now, commit, dump, rows, table
from hidennbench.products import common_chidenn as ch
from hidennbench.interp.fem import QuadraticFEM

OUT = V / "out/review30/static"


def data(ex, k):
    assert ex in ["E8", "E9"] and k.startswith(ex + "_train_")
    metadata = rd(REP / (ex + ".json"))
    assert k in metadata["split"]["train"]
    base = next((COMP / "work/stores").glob(ex + "_*"))
    assert sha(base / "index.json") == metadata["index_sha256"]
    group = zarr.open_group(str(base / (k + ".zarr")), mode="r")
    assert (
        group.attrs["solver"] == "CalculiX 2.21 C3D10"
        and group.attrs["split"] == "train"
    )
    x = group["mesh/coords"][:].astype(float)
    cells = group["mesh/tets"][:].astype(np.int64)
    knobs = rd(base / "index.json")["params"]
    mu = np.array([group["params"].attrs[p["name"]] for p in knobs])
    n = int(cells[:, :4].max()) + 1
    mesh = ch.Mesh(x[:n], cells[:, :4].copy())
    check = QuadraticFEM(mesh)
    assert np.array_equal(check.conn_q, cells) and mesh.signed_volumes().min() > 0
    np.testing.assert_allclose(check.nodes, x, atol=6e-6, rtol=0)
    return group, x, cells, mu, mesh


def thermal():
    k = "E8_train_0000"
    group, x, cells, mu, mesh = data("E8", k)
    free = np.setdiff1d(np.arange(x.size), ch.ChipPackage().symmetry_dofs(x))
    start = time.monotonic()
    disp, info = ch.solve("E8", x, cells, group["mesh/elem_part"][:], mu, free)
    ref = group["fields/displacement"][0].ravel()
    assert disp.size == free.size and np.isfinite(disp).all() and free.size == 41412
    assert 3 * 17 + 2 in free and not ref[np.setdiff1d(np.arange(x.size), free)].any()
    return dict(
        case=k,
        active=len(free),
        seconds=time.monotonic() - start,
        solver=info,
        samples_valid=bool(np.isfinite(ref[free]).all()),
        reference="C3D10_linear_thermal",
        scored=False,
    )


def pressure(k):
    group, x, conn, mu, mesh = data("E9", k)
    base = V / "out/E9_nlgeom_h160" / k
    receipt = rd(base / "verified.json")
    assert (
        receipt["case"] == k
        and receipt["split"] == "train"
        and sha(base / "job.inp") == receipt["deck"]
    )
    assert sha(base / "u.npz") == receipt["sha"]
    text = (base / "job.inp").read_text()
    assert "*STEP, NLGEOM" in text and "*DLOAD" in text
    np.testing.assert_allclose(
        [mu[3], ch.Housing().nu],
        np.fromstring(text.split("*ELASTIC\n")[1].splitlines()[0], sep=","),
    )
    # C-HiDeNN pressure_load selects Housing facets on the original mesh.
    part = ch.Housing()
    part.mesh = ch.Mesh(
        mesh.nodes - [0.0, 0.0, mesh.nodes[:, 2].min()], mesh.elems.copy()
    )
    total = 0
    for j, load in enumerate(mu[4:]):
        tri = part.load_facets(j)
        a, b, c = mesh.nodes[tri].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)[:, 2] / 2
        assert (area < 0).all()
        total -= area.sum() * load
    nominal = sum(rd(base / "run.json")["config"]["nominal_N"])
    assert np.isclose(total, nominal, rtol=1.0e-6)
    return dict(
        key=k,
        undeformed=total,
        reference_nominal=nominal,
        follower=-receipt["reaction_z_N"],
        relative_shift=abs(total + receipt["reaction_z_N"]) / total,
        c_operator="linear",
        required="NLGEOM",
        compatible=False,
    )


if __name__ == "__main__":
    assert (
        __debug__
        and sys.argv[1:] == ["--training"]
        and not list(OUT.glob("*/run.json"))
    )
    root = OUT / commit()[:10]
    record(
        root,
        dict(
            example="E8_train_0000",
            split="train",
            test=False,
            static=sha(ch.__file__),
            sampler=sha(H / "src/hidennbench/interp/chidenn.py"),
            p=ch.SETTINGS,
            degree=ch.DEGREE,
        ),
    )
    evidence = [pressure(k) for k in rd(REP / "E9.json")["split"]["train"]]
    assert len(evidence) == 180
    table(root / "pressure.csv", evidence)
    print(now(), "pressure checked", flush=True)
    dump(root / "thermal.json", thermal())
    dump(
        root / "finished.json",
        dict(
            at=now(),
            pressure=sha(root / "pressure.csv"),
            thermal=sha(root / "thermal.json"),
        ),
    )
