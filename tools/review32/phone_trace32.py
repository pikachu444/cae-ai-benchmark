"""Check actual midside supports; transfer loaded edge forces through the C-HiDeNN trace."""

import sys
from pathlib import Path
import numpy as np
from context import V, commit, sha, rows, record, now, table, rd, dump

HA = Path.home() / "projects/repos/hidenn-ai"
sys.path.insert(0, str(HA / "src"))
from hidennbench.products.reindex import quadratic_order
from hidennbench.products import common_chidenn as ch, nonlinear as nl
from hidennbench.simplex import edges_of

BASE = V.parents[1] / "Phase02/geometry_v2"
D = V / "out/review32/phone"
TARGET = D / "supports"


def check_support(cells, mask):
    n = cells[:, :4].max() + 1
    pairs = np.zeros((len(mask) - n, 2), int)
    for k, edge in enumerate(edges_of(3)):
        pairs[cells[:, 4 + k] - n] = cells[:, edge]
    ends = mask[pairs].all(1)
    bad = mask[n:] & ~ends
    return int(bad.sum())


def inspect(r, probe):
    path = BASE / r["path"]
    assert r["split"] == "train" and sha(path / "fe.inp") == r["deck"]
    with np.load(path / "mesh.npz") as z:
        x = z["xyz"]
        c = np.concatenate([z[k] for k in ("PANEL", "PAD", "FRAME", "BUSH")]) - 1
        fixed = np.zeros_like(x, dtype=bool)
        fixed[z["edge"] - 1] = True
        fixed[z["sym"] - 1, 0] = True
    q = quadratic_order(x, c)
    x = q.forward(x)
    fixed = q.forward(fixed)
    c = q.inverse[c]
    bad = check_support(c, fixed)
    info = dict(unsupported_dofs=bad, trace="not sampled")
    if not probe or bad:
        return info
    xyz = x[: q.vertices]
    it = ch.CHiDeNN(ch.Mesh(xyz, c[:, :4].copy()), **ch.SETTINGS)
    trace, _ = nl.edge_trace(it, x, c)
    rows0 = (path / "fe.inp").read_text().split("*CLOAD\n")[1].split("*")[0]
    loads = np.fromstring(rows0.strip().replace("\n", ","), sep=",").reshape(-1, 3)
    fz = np.zeros(len(x))
    np.add.at(fz, q.inverse[loads[:, 0].astype(int) - 1], loads[:, 2])
    assert not fz[fixed[:, 2]].any()
    fixed_z = fixed[: q.vertices, 2]
    # Zero trace at constrained edge DOFs exactly as in the static solver.
    P = trace[:, ~fixed_z].multiply((~fixed[:, 2])[:, None]).tocsr()
    reduced = P.T @ fz
    u = np.random.default_rng(41).standard_normal(P.shape[1])
    assert not (P @ u)[fixed[:, 2]].any()
    error = abs(reduced @ u - fz @ (P @ u))
    assert error < 1e-11
    return dict(
        unsupported_dofs=bad,
        trace="checked",
        work_error_Nmm=error,
        raw_N=float(fz.sum()),
        reduced_N=float(reduced.sum()),
        max_affine_mm=float(abs(trace @ xyz - x).max()),
    )


def main():
    assert sha(D / "mapping.csv") == rd(D / "finished.json")["sha"]
    train = [r for r in rows(BASE / "out/phone10/checked.csv") if r["split"] == "train"]
    assert [r["key"] for r in train] == [
        r["key"] for r in rows(D / "mapping.csv") if r["status"] == "mapped"
    ]
    layouts = {
        r["key"]: r["layout"]
        for r in rows(BASE / "out/verified.csv")
        if r["case"] == "09" and r["split"] == "train"
    }
    record(
        TARGET,
        dict(
            train=sha(D / "mapping.csv"),
            sample="first train per layout",
            solver=commit(HA),
            settings=ch.SETTINGS,
        ),
    )
    results = []
    seen = set()
    for r in train:
        layout = layouts[r["key"]]
        info = inspect(r, layout not in seen)
        seen.add(layout)
        results.append(dict(key=r["key"], layout=layout, **info))
        table(TARGET / "trace.csv", results)
        print(now(), results[-1], flush=True)
    dump(TARGET / "finished.json", dict(at=now(), sha=sha(TARGET / "trace.csv")))


if __name__ == "__main__":
    assert __debug__
    main()
