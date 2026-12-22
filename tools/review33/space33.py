"""Post hoc strain-norm decomposition, never a prediction or an input to the solver."""

from pathlib import Path
from context import V, record, sha, commit, table, dump, rd, now
from phone33 import (
    HA,
    BASE,
    D as PHONE,
    roster,
    cholesky,
    SYSTEM,
    ch,
    lt,
    quadratic_order,
)
from hidennbench.products import nonlinear as nl
from hidennbench.interp.fem import QuadraticFEM
import numpy as np
import scipy.sparse as sp
import sys

D = V / "out/review33/diagnosis"


def crossing(cells, tags, vertices):
    # All elements sharing at least one corner with another material.
    lo, hi = np.full(vertices, max(tags)), np.full(vertices, min(tags))
    for col in cells[:, :4].T:
        np.minimum.at(lo, col, tags)
        np.maximum.at(hi, col, tags)
    return (lo != hi)[cells[:, :4]].any(1)


def energies(G, F, wl, wm, error):
    g = (G @ error).reshape(-1, 3, 3)
    e = g @ F
    sym = 0.5 * (e + e.transpose(0, 2, 1))
    return wl * np.trace(sym, axis1=1, axis2=2) ** 2 + 2 * wm * (sym**2).sum((1, 2))


def decompose(
    x, cells, free, lam, mu, y, u, tags, nonlinear=False, solve=cholesky, *, point=None
):
    # Linearized C3D10 strain norm of the field difference. For NLGEOM
    # measure sym(F_ref^T grad(delta u)), excluding geometric/follower work.
    n = cells[:, :4].max() + 1
    mesh = ch.Mesh(x[:n], cells[:, :4].copy())
    it = ch.CHiDeNN(mesh, **ch.SETTINGS)
    trace, _ = nl.edge_trace(it, x, cells)
    P = []
    for j in range(3):
        a = trace[:, free[:n, j]].multiply(free[:, j, None]).tocsr()
        a.eliminate_zeros()
        np.testing.assert_allclose(
            a @ u[:n, j][free[:n, j]], u[:, j], atol=1e-9, rtol=1e-9
        )
        P.append(a)
    q = QuadraticFEM(mesh)
    np.testing.assert_array_equal(cells, q.conn_q)
    G, w = nl.volume(q, cells, lt.tetra_four())
    wl = w * np.repeat(lam, 4)
    wm = w * np.repeat(mu, 4)
    eye = np.eye(3)
    F = (
        (eye + (G @ y).reshape(-1, 3, 3).transpose(0, 2, 1))
        if nonlinear
        else np.broadcast_to(eye, (len(w), 3, 3))
    )
    error = y - u
    rhs = [np.zeros(a.shape[1]) for a in P]
    blocks = [[None] * 3 for _ in range(3)]
    indices = np.arange(len(w), dtype=np.int32)
    for i in range(3):
        for j in range(i, 3):
            outer = F[:, i, :, None] * F[:, j, None, :]
            C = outer * wl[:, None, None] + wm[:, None, None] * (
                outer.transpose(0, 2, 1)
                + eye * np.sum(F[:, i] * F[:, j], 1)[:, None, None]
            )
            mat = sp.bsr_matrix(
                (C, indices, np.arange(len(w) + 1)), shape=(len(w) * 3,) * 2
            )
            K = (G.T @ (mat @ G)).tocsr()
            rhs[i] += P[i].T @ (K @ error[:, j])
            if i != j:
                rhs[j] += P[j].T @ (K.T @ error[:, i])
            block = P[i].T @ (K @ P[j])
            blocks[i][j] = block
            blocks[j][i] = block.T
    A = sp.bmat(blocks, format="csc")
    del blocks, mat, K
    rhs = np.concatenate(rhs)
    coef = solve(A, rhs)
    residual = np.linalg.norm(A @ coef - rhs) / np.linalg.norm(rhs)
    if not residual < 1e-6:
        raise ValueError("diagnostic projection failed")
    parts = np.split(coef, np.cumsum([a.shape[1] for a in P])[:-1])
    inside = np.column_stack([a @ b for a, b in zip(P, parts)])

    def term(e):
        return energies(G, F, wl, wm, e).reshape(-1, 4).sum(1)

    full = term(error)
    orth = term(error - inside)
    fitting = term(inside)
    check = abs(full.sum() - orth.sum() - fitting.sum()) / full.sum()
    assert check < 1e-6 and full.min() >= 0
    mark = crossing(cells, tags, n)
    region = {
        str(tag): float(full[tags == tag].sum() / full.sum()) for tag in set(tags)
    }
    details = {}
    if point is not None:
        assert free[point, 2] and y[point, 2] != 0
        sign = np.sign(y[point, 2])
        # Signed components in the direction of the reference. These need
        # not have the same sign, even though the energy terms are positive.
        details = dict(
            shortfall_mm=sign * error[point, 2],
            outside_mm=sign * (error - inside)[point, 2],
            inside_mm=sign * inside[point, 2],
        )
    return dict(
        **details,
        orthogonal_pct=100 * orth.sum() / full.sum(),
        in_space_pct=100 * fitting.sum() / full.sum(),
        closure=check,
        solve_residual=residual,
        interface_element_pct=100 * mark.mean(),
        interface_volume_pct=100 * w.reshape(-1, 4)[mark].sum() / w.sum(),
        interface_error_pct=100 * full[mark].sum() / full.sum(),
        relative_L2=100 * np.linalg.norm(error) / np.linalg.norm(y),
        region_fraction=region,
    )


def study1(ex):
    from tdinputs28 import setup, inputs
    from equilibrium30 import reference
    import torch

    torch.set_num_threads(1)
    base, params, train = setup(ex)
    key = train[0]
    assert key == ex + "_train_0000"
    op, _, identity = inputs(ex, key, base, params)
    y, digest, _ = reference(ex, base, key)
    path = next((V / "out/review32/product" / ex).glob("*/check.json"))
    info = rd(path)
    assert (
        key == info["key"]
        and digest == info["ref"]
        and sha(path.parent / "displacement.npz") == info["pred"]
    )
    u = np.load(path.parent / "displacement.npz")["u"]
    lam = op.lam.numpy().reshape(-1)
    mu = op.mu.numpy().reshape(-1)
    tags = np.unique(lam, return_inverse=True)[1].reshape(-1)
    return (
        op.x.numpy(),
        op.tets.numpy(),
        op.free.numpy(),
        lam,
        mu,
        y.numpy(),
        u,
        tags,
        ex == "E9",
    ), dict(key=key, operator=identity, ref=digest, pred=info["pred"], split="train")


def phone(r):
    assert r["split"] == "val"
    path = BASE / r["path"]
    dest = PHONE / r["key"]
    report = rd(dest / "done.json")
    assert (
        sha(dest / "prediction.npz") == report["sha"]
        and sha(path / "u.npz") == r["disp"]
    )
    assert (
        sha(path / "fe.inp") == r["deck"]
        and sha(path / "mesh.npz") == rd(dest / "run.json")["config"]["mesh"]
    )
    text = (path / "fe.inp").read_text()
    with np.load(path / "mesh.npz") as z:
        x = z["xyz"]
        free = np.ones_like(x, bool)
        free[z["edge"] - 1] = False
        free[z["sym"] - 1, 0] = False
        c = np.concatenate([z[k] for k in SYSTEM]) - 1
        tags = np.concatenate([np.full(len(z[k]), i) for i, k in enumerate(SYSTEM)])
    q = quadratic_order(x, c)
    props = [
        list(
            map(
                float,
                text.split("*MATERIAL,NAME=" + k + "\n*ELASTIC\n")[1]
                .splitlines()[0]
                .split(","),
            )
        )
        for k in SYSTEM
    ]
    L, M = ch.lame(*np.array(props)[tags].T)
    y = np.load(path / "u.npz")["u"]
    u = np.load(dest / "prediction.npz")["u"]
    return (
        q.forward(x),
        q.inverse[c],
        q.forward(free),
        L,
        M,
        q.forward(y),
        q.forward(u),
        tags,
    ), dict(key=r["key"], ref=r["disp"], pred=report["sha"], split="val")


def run(name):
    case, meta = (
        study1(name)
        if name in ("E8", "E9")
        else phone(next(r for r in roster() if r["key"] == name))
    )
    path = D / meta["key"]
    record(
        path,
        dict(**meta, solver=commit(HA), projection_only=True, settings=ch.SETTINGS),
    )
    print(now(), "diagnose", name, flush=True)
    result = decompose(*case)
    dump(path / "done.json", dict(**meta, **result, at=now()))
    print(now(), name, result, flush=True)


if __name__ == "__main__":
    assert __debug__
    run(sys.argv[1])
