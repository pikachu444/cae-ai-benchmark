"""Train-only integrity check for material, face, constraint, load and field transfer."""

from pathlib import Path
import sys
import numpy as np
from context import V, sha, commit, rows, table, record, dump, now, rd

HA = Path.home() / "projects/repos/hidenn-ai"
sys.path.insert(0, str(HA / "src"))
from hidennbench.products.reindex import quadratic_order
from hidennbench.interp.fem import QuadraticFEM
from hidennbench import Mesh
from applicability30 import BASE, SYSTEM, SPLIT

D = V / "out/review32/phone"


def section(text, key):
    return text.split(key + "\n", 1)[1].split("*")[0].strip()


def check(row):
    assert row["split"] == "train"
    folder = BASE / row["path"]
    inp = folder / "fe.inp"
    assert sha(inp) == row["deck"] == rd(folder / "mesh.json")["inp"]
    assert sha(folder / "u.npz") == row["disp"]
    with np.load(folder / "u.npz") as z:
        u = z["u"]
    text = inp.read_text()
    with np.load(folder / "mesh.npz") as z:
        x = z["xyz"]
        conn = np.concatenate([z[k] for k in SYSTEM]) - 1
        nodes = np.fromstring(
            section(text, "*NODE").replace("\n", ","), sep=","
        ).reshape(-1, 4)
        np.testing.assert_array_equal(nodes[:, 0], np.arange(1, len(x) + 1))
        np.testing.assert_allclose(nodes[:, 1:], x, atol=1e-6, rtol=0)
        for group in SYSTEM:
            c = np.fromstring(
                section(text, "*ELEMENT,TYPE=C3D10,ELSET=" + group).replace("\n", ","),
                dtype=np.int64,
                sep=",",
            ).reshape(-1, 11)
            np.testing.assert_array_equal(c[:, 1:], z[group])
        assert section(text, "*BOUNDARY") == "EDGE,1,3\nSYM,1,1"
        fixed = np.zeros_like(x, dtype=bool)
        for key, width in [("EDGE", 3), ("SYM", 1)]:
            ids = np.fromstring(
                section(text, "*NSET,NSET=" + key).replace("\n", ","),
                dtype=np.int64,
                sep=",",
            )
            np.testing.assert_array_equal(np.sort(ids), np.sort(z[key.lower()]))
            fixed[ids - 1, :width] = True
        assert not np.any(x[z["sym"] - 1, 0])
    force = np.zeros_like(x)
    loads = np.fromstring(section(text, "*CLOAD").replace("\n", ","), sep=",").reshape(
        -1, 3
    )
    assert (loads[:, 1] == 3).all() and (loads[:, 2] < 0).all()
    np.add.at(force[:, 2], loads[:, 0].astype(int) - 1, loads[:, 2])
    assert np.isfinite(u).all() and not u[fixed].any() and not force[fixed].any()
    assert abs(force.sum() + float(row["rf_z_half_N"])) < 0.001
    q = quadratic_order(x, conn)
    back = q.inverse[conn]
    mesh = Mesh(q.forward(x)[: q.vertices], back[:, :4].copy())
    assert mesh.signed_volumes().min() > 0
    fem = QuadraticFEM(mesh)
    np.testing.assert_array_equal(fem.conn_q, back)
    np.testing.assert_array_equal(q.original[back], conn)
    for a in (x, u, fixed, force):
        np.testing.assert_array_equal(q.restore(q.forward(a)), a)
    delta = abs((force * u).sum() - (q.forward(force) * q.forward(u)).sum())
    assert delta < 1e-12 and not q.forward(u)[q.forward(fixed)].any()
    gap = float(np.max(abs(q.forward(x) - fem.nodes)))
    assert gap <= 6e-6
    return dict(
        vertices=q.vertices,
        nodes=len(x),
        fixed_mid=int(q.forward(fixed)[q.vertices :].any(1).sum()),
        loaded_mid=int(q.forward(force)[q.vertices :].any(1).sum()),
        max_gap_mm=gap,
        force_N=force.sum(),
        work_error_Nmm=delta,
        status="mapped",
    )


def main():
    train = [r for r in rows(BASE / "out/phone10/checked.csv") if r["split"] == "train"]
    assert len(train) == 32 and {r["key"] for r in train} == {
        r["key"] for r in rows(SPLIT) if r["split"] == "train" and r["case"] == "09"
    }
    record(
        D,
        dict(
            train=[(r["key"], r["deck"], r["disp"]) for r in train],
            solver=commit(HA),
            split=sha(SPLIT),
        ),
    )
    results = []
    for row in train:
        if (D.parent / "STOP").exists():
            raise InterruptedError
        try:
            info = check(row)
        except (AssertionError, ValueError) as exc:
            import traceback

            traceback.print_exc()
            info = dict(
                status="rejected",
                reason=str(exc)[:210],
                line=traceback.extract_tb(exc.__traceback__)[1].lineno,
            )
        results.append(dict(key=row["key"], **info))
        table(D / "mapping.csv", results)
        print(now(), row["key"], info, flush=True)
    dump(D / "finished.json", dict(at=now(), sha=sha(D / "mapping.csv")))


if __name__ == "__main__":
    assert __debug__
    main()
