"""Same cells, clamps and four tip-corner forces. Separate admissible space and integration."""

import sys, shutil
from pathlib import Path
from itertools import permutations
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from context import V, record, sha, dump, now, commit, table
from coupon33 import HA
from hidennbench import CHiDeNN, Mesh
from hidennbench.interp.fem import LinearFEM, QuadraticFEM
from hidennbench.references import calculix as cc
from hidennbench.products import linear_trace as lt, nonlinear as nl
from hidennbench.products.common_chidenn import SETTINGS
from hidennbench.simplex import simplex_rule

D = V / "out/review33/static"


def beam(m=1):
    # Consistent Freudenthal split with the same body diagonal in each brick.
    dim = (8 * m + 1, 2 * m + 1, 2 * m + 1)
    vertices = np.indices(dim).reshape(3, -1).T / m
    cells = []
    for origin in np.ndindex(*(n - 1 for n in dim)):
        for path in permutations(range(3)):
            offset = np.vstack(
                [np.zeros(3, int), np.eye(3, dtype=int)[list(path)].cumsum(0)]
            )
            cells.append(np.ravel_multi_index((offset + origin).T, dim))
    return Mesh(vertices, np.array(cells))


def tip(x):
    f = np.zeros_like(x)
    corners = (x[:, 0] == 8) & np.isin(x[:, 1], [0, 2]) & np.isin(x[:, 2], [0, 2])
    f[corners, 2] = -0.25
    assert f.sum() == -1
    return f


def on_free(x):
    return np.broadcast_to((x[:, 0] > 0)[:, None], x.shape).copy()


def lagrange(it, E, nu, rule):
    G, w = nl.volume(it, it.mesh.elems, rule)
    I = np.broadcast_to(np.eye(3), (len(w), 3, 3))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    K = nl.stiffness(G, I, np.zeros_like(I), w, lam, mu)
    order = np.arange(K.shape[0]).reshape(3, -1).T.ravel()
    return K[order][:, order]


def run(m, E, nu):
    dest = D / f"m{m}"
    mesh = beam(m)
    n = mesh.n_elems
    q = QuadraticFEM(mesh)
    a = np.array([[0.001, 0.0007, 0.0], [0.0, 0.0, 0.0], [0.0003, 0.0, 0.0]])
    strain = (a + a.T) / 2
    exact = (
        32
        * E
        / (1 + nu)
        * ((strain**2).sum() + nu / (1 - 2 * nu) * np.trace(strain) ** 2)
    )
    record(
        dest,
        dict(
            package=commit(HA),
            ccx=sha(shutil.which("ccx")),
            subdivision=m,
            young=E,
            nu=nu,
            load_N=-1,
            settings=SETTINGS,
        ),
    )
    results = []
    for it, etype, cells in [
        (LinearFEM(mesh), "C3D4", mesh.elems),
        (q, "C3D10", q.conn_q),
    ]:
        x = it.nodes
        f = tip(x)
        bc = {i: np.flatnonzero(x[:, 0] == 0) for i in range(3)}
        u, _ = cc.solve(dest / etype, x, cells, etype, E, nu, bc, f, nt=1)
        Kcc, gdof = cc.export_stiffness(
            dest / (etype + "_matrix"), x, cells, etype, E, nu, bc, nt=1
        )
        K = lagrange(it, E, nu, lt.tetra_four())
        rel = sp.linalg.norm(Kcc - K[gdof][:, gdof]) / sp.linalg.norm(Kcc)
        compliance = np.sum(f * u)
        local = f.ravel()[gdof]
        computed = spsolve(K[gdof][:, gdof], local)
        diff = np.linalg.norm(computed - u.ravel()[gdof]) / np.linalg.norm(computed)
        vec = (x @ a.T).ravel()
        patch = abs(vec @ (K @ vec) / exact - 1)
        results.append(
            dict(
                kind=etype,
                tip_mm=compliance,
                stiffness_N_mm=1 / compliance,
                grad_rule="CalculiX",
                affine_error=patch,
                matrix_diff=rel,
                disp_diff=diff,
            )
        )
        assert rel < 1e-7 and diff < 1e-5 and patch < 1e-10
    x = q.nodes
    fixed = ~on_free(x)
    ref = compliance
    for power in [1, 2]:
        it = CHiDeNN(mesh, **dict(SETTINGS, p=power))
        common = dict(
            kind="C-H p" + str(power), fallback=int((it.p_node != power).sum())
        )
        for name, rule in [
            ("tet4", lt.tetra_four()),
            ("jac8", simplex_rule(3, 2)),
            ("jac64", simplex_rule(3, 6)),
        ]:
            reduced, maps = lt.assemble(
                it, x, q.conn_q, ~fixed, np.full(n, E), np.full(n, nu), rule
            )
            u, ratio = lt.load_solution(reduced, maps, f)
            if name == "tet4":
                # Map the exact same vertex unknowns into the C3D10 bilinear form.
                P = sp.block_diag(maps, format="csr")[
                    np.arange(3 * len(x)).reshape(3, -1).T.ravel()
                ]
                restrict = P.T @ K @ P
                load = P.T @ f.ravel()
                projected = load @ spsolve(restrict.tocsc(), load)
                results.append(
                    dict(
                        **common,
                        grad_rule="projected C3D10",
                        tip_mm=projected,
                        stiffness_N_mm=1 / projected,
                    )
                )
            comp = np.sum(f * u)
            # Full-space affine reproduction independent of the clamp.
            G = nl.volume(it, q.conn_q, rule)
            g, w = G
            err = np.max(np.abs((g @ mesh.nodes).reshape(-1, 3, 3) - np.eye(3)))
            grad = (g @ (mesh.nodes @ a.T)).reshape(-1, 3, 3)
            strain = (grad + grad.transpose(0, 2, 1)) / 2
            energy = (
                E
                / (1 + nu)
                * np.dot(
                    w,
                    (strain**2).sum((1, 2))
                    + nu / (1 - 2 * nu) * np.trace(strain, axis1=1, axis2=2) ** 2,
                )
            )
            results.append(
                dict(
                    **common,
                    grad_rule=name,
                    tip_mm=comp,
                    stiffness_N_mm=1 / comp,
                    affine_error=abs(energy / exact - 1),
                    gradient_error=err,
                    residual=ratio,
                )
            )
            assert err < 1e-7 and abs(energy / exact - 1) < 1e-7
    for r in results:
        r["stiffness_ratio"] = r["stiffness_N_mm"] * ref
    table(dest / "patch.csv", results)
    dump(dest / "finished.json", dict(sha=sha(dest / "patch.csv"), at=now()))


if __name__ == "__main__":
    assert __debug__
    run(int(sys.argv[1]), 2200.0, 0.35)
