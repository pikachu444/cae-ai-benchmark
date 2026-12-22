"""Solve the eight development designs only, then join to sealed review16 baselines."""

import ctypes, os, time, resource, sys
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from context import V, record, commit, sha, dump, rd, rows, now, table
from coupon33 import HA
from hidennbench.products import linear_trace as lt, common_chidenn as ch
from hidennbench.products.reindex import quadratic_order

D = V / "out/review33/phone"
B = V / "out/review16/baselines/09"
BASE = V.parents[1] / "Phase02/geometry_v2"
FOLDER = BASE / "out/phone10"
SYSTEM = ("PANEL", "PAD", "FRAME", "BUSH")
LIB = D.parent / "solver/factor.so"


def cholesky(K, f):
    if K.shape != (len(f), len(f)) or not np.isfinite(K.data).all():
        raise ValueError("dimensions/values")
    A = sp.triu(K, format="csc")
    A.sum_duplicates()
    A.sort_indices()
    fn = ctypes.CDLL(str(LIB)).solve33
    dp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, ip, ip, dp, dp, dp]
    x = np.empty_like(f)
    if fn(len(f), A.indptr, A.indices, A.data, f, x) != 0:
        raise ArithmeticError("sparse factorization")
    return x


def roster():
    assert sha(FOLDER / "checked.csv") == rd(FOLDER / "complete.json")["sha"]
    expected = {
        r["key"]: r["layout"]
        for r in rows(BASE / "conf/split.csv")
        if r["split"] == "val" and r["case"] == "09"
    }
    val = [
        dict(r, layout=expected[r["key"]])
        for r in rows(FOLDER / "checked.csv")
        if r["split"] == "val"
    ]
    lock = rd(B / "verified.json")
    assert lock["details"] == sha(B / "cases.csv") and lock["train"] == 32
    assert (
        {r["key"] for r in val}
        == set(expected)
        == {r["id"] for r in rows(B / "cases.csv")}
    )
    assert len(expected) == len(val) == 8
    return val


def deploy(row):
    if row["split"] != "val":
        raise ValueError("development validation only")
    src = BASE / row["path"]
    assert sha(src / "fe.inp") == row["deck"] == rd(src / "mesh.json")["inp"]

    def section(key):
        return text.split(key + "\n")[1].split("*")[0].strip()

    text = (src / "fe.inp").read_text()
    assert section("*BOUNDARY") == "EDGE,1,3\nSYM,1,1" and "*STEP\n*STATIC\n" in text
    with np.load(src / "mesh.npz") as data:
        x = data["xyz"]
        cells = np.concatenate([data[k] for k in SYSTEM]) - 1
        pr = []
        for k in SYSTEM:
            assert f"*SOLID SECTION,ELSET={k},MATERIAL={k}" in text
            E, nu = map(float, section(f"*MATERIAL,NAME={k}\n*ELASTIC").split(","))
            pr.append(np.tile([E, nu], (len(data[k]), 1)))
            line = section(f"*ELEMENT,TYPE=C3D10,ELSET={k}")
            cc = np.fromstring(line.replace("\n", ","), dtype=int, sep=",").reshape(
                -1, 11
            )
            np.testing.assert_array_equal(cc[:, 1:], data[k])
        young, nu = np.concatenate(pr).T
        node = np.fromstring(section("*NODE").replace("\n", ","), sep=",").reshape(
            -1, 4
        )
        np.testing.assert_allclose(node[:, 1:], x, rtol=0, atol=1e-6)
        free = np.ones_like(x, bool)
        for group, dof in [("EDGE", 3), ("SYM", 1)]:
            ids = np.fromstring(
                section("*NSET,NSET=" + group).replace("\n", ","), dtype=int, sep=","
            )
            np.testing.assert_array_equal(np.sort(data[group.lower()]), np.sort(ids))
            free[ids - 1, :dof] = False
    force = np.zeros_like(x)
    load = np.fromstring(section("*CLOAD").replace("\n", ","), sep=",").reshape(-1, 3)
    assert (load[:, 1] == 3).all()
    np.add.at(force[:, 2], load[:, 0].astype(int) - 1, load[:, 2])
    assert abs(force.sum() + 2) < 1e-8 and not force[~free].any()
    q = quadratic_order(x, cells)
    x, free, force = (q.forward(v) for v in (x, free, force))
    cells = q.inverse[cells]
    it = ch.CHiDeNN(ch.Mesh(x[: q.vertices], cells[:, :4].copy()), **ch.SETTINGS)
    print(now(), row["key"], "assemble", q.vertices, len(cells), flush=True)
    K, P = lt.assemble(it, x, cells, free, young, nu)
    print(now(), row["key"], "factor", K.shape, K.nnz, flush=True)
    u, r = lt.load_solution(K, P, force, cholesky)
    assert not np.any(u[~free]) and np.isfinite(u).all()
    return q.restore(u), float(r), q.vertices


def score(row, u):
    src = BASE / row["path"]
    assert sha(src / "u.npz") == row["disp"]
    with np.load(src / "u.npz") as data:
        ref = data["u"]
    with np.load(src / "mesh.npz") as data:
        ids = np.unique(data["PANEL"]) - 1
    panel = float(np.abs(u[ids, 2]).max())
    actual = float(np.abs(ref[ids, 2]).max())
    assert abs(actual - float(row["panel_mm"])) < 1e-9 and u.shape == ref.shape
    base = {r["model"]: r for r in rows(B / "cases.csv") if r["id"] == row["key"]}
    assert int(base["zero"]["components"]) == ref.size
    np.testing.assert_allclose(
        np.square(ref).sum(), float(base["zero"]["ref_mm2"]), rtol=1e-6
    )
    return dict(
        components=u.size,
        relative_pct=float(100 * np.linalg.norm(u - ref) / np.linalg.norm(ref)),
        rmse_mm=float(np.mean((u - ref) ** 2) ** 0.5),
        panel_mm=panel,
        ref_mm=actual,
        bias_mm=panel - actual,
        **{key: float(b["relative_pct"]) for key, b in base.items()},
    )


def main():
    jobs = roster()
    for r in jobs:
        dest = D / r["key"]
        if (D.parent / "STOP").exists():
            break
        t = time.monotonic()
        record(
            dest,
            dict(
                split="val",
                id=r["key"],
                deck=r["deck"],
                mesh=sha(BASE / r["path"] / "mesh.npz"),
                operator=sha(lt.__file__),
                solver=commit(HA),
                properties=SYSTEM,
                settings=ch.SETTINGS,
                quad="tet4",
                factor=sha(LIB),
                baseline=sha(B / "cases.csv"),
            ),
        )
        try:
            u, res, n = deploy(r)
            with (dest / "prediction.npz").open("xb") as f:
                np.savez_compressed(f, u=u)
            report = dict(
                key=r["key"],
                layout=r["layout"],
                sha=sha(dest / "prediction.npz"),
                residual=res,
                vertices=n,
                **score(r, u),
            )
        except Exception as e:
            dump(
                dest / "failure.json",
                dict(at=now(), error=type(e).__name__, reason=str(e)),
            )
            raise
        report.update(
            at=now(),
            seconds=time.monotonic() - t,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        dump(dest / "done.json", report)
        table(
            D / "validation.csv",
            [
                rd(D / j["key"] / "done.json")
                for j in jobs
                if (D / j["key"] / "done.json").exists()
            ],
        )
        print(now(), r["key"], "verified", report["relative_pct"], flush=True)
    if all((D / j["key"] / "done.json").exists() for j in jobs):
        dump(D / "finished.json", dict(at=now(), sha=sha(D / "validation.csv")))


if __name__ == "__main__":
    assert __debug__
    main()
