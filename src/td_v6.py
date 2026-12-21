"""Reviewed local PGD for HiDeNN-TD. Keep the original family and interpolation API.
Source solve loop adapted from hidennbench/tdgen/pgd.py, pinned below. No test access.
"""

from dataclasses import dataclass, field
import time
import inspect
import hashlib
from pathlib import Path
import numpy as np
import scipy.sparse.linalg as sla
from hidennbench.tdgen import pgd as original

ORIGINAL_SHA = "372a454c23b3f7486fe02641a8ed238bc5add9c6727edfb48e9c0ac9ae874ad9"
if hashlib.sha256(Path(inspect.getfile(original)).read_bytes()).hexdigest() != ORIGINAL_SHA:
    raise RuntimeError("review the changed PGD base before running")


@dataclass
class PGDResult(original.PGDResult):
    reason: str = "max_modes"
    timing: dict = field(default_factory=dict)
    pcg_log: list = field(default_factory=list)


class PGDSolver(original.PGDSolver):
    """Preserve the mathematical update. Validate linear solves and reject stale modes."""

    def __init__(self, fam, precond, verbose=False):
        super().__init__(fam, precond, verbose)
        self.pcg_log = []

    def _pcg(self, A, b, x0=None, rtol=1e-8):
        iterations = 0

        def iteration(_):
            nonlocal iterations
            iterations += 1

        if not np.isfinite(b).all():
            raise FloatingPointError("nonfinite RHS")
        solution, info = sla.cg(
            A, b, x0=x0, rtol=rtol, atol=0.0, M=self.M_inv, maxiter=500, callback=iteration
        )
        self.n_spatial_solves += 1
        self.n_cg += iterations
        residual = float(np.linalg.norm(b - A @ solution))
        reference = float(np.linalg.norm(b))
        relative = residual / reference if reference else residual
        self.pcg_log.append(
            dict(info=int(info), iterations=iterations, residual=residual, relative=relative)
        )
        if (
            info != 0
            or not np.isfinite(solution).all()
            or not np.isfinite(relative)
            or residual > rtol * reference
        ):
            raise ArithmeticError(
                f"PCG failed info={info}, relative residual={relative}, tolerance={rtol}"
            )
        return solution

    def solve(
        self,
        max_modes: int = 20,
        fp_iters: int = 10,
        fp_tol: float = 1e-4,
        update_sweeps: int = 3,
        tol: float = 1e-5,
        callback=None,
    ) -> PGDResult:
        if min(max_modes, fp_iters) < 1:
            raise ValueError("positive mode and fixed point budget required")
        started = time.perf_counter()
        callback_s = 0.0
        fam = self.fam
        T, Lt = len(fam.K_terms), len(fam.f_terms)
        P = len(fam.dims)
        Fl = np.stack(fam.f_terms)  # (Lt, n_g, n)
        ones = [np.ones((1, d.n)) for d in fam.dims]
        U = np.zeros((0, fam.n))
        F = [np.zeros((0, d.n)) for d in fam.dims]
        Q = np.zeros((T, fam.n_g, 0, 0))  # u_j^T K_t[g] u_k
        Fv = np.zeros((Lt, fam.n_g, 0))  # f_l[g] . u_k
        res = PGDResult(U, F)
        res.pcg_log = self.pcg_log

        def finish(reason):
            res.reason = reason
            res.timing.update(
                iterations_s=time.perf_counter() - started - callback_s, callbacks_s=callback_s
            )
            return res

        # load norm for the stopping criterion: energy of the first mode
        e_first = None
        for m in range(max_modes):
            phi = [np.ones((1, d.n)) for d in fam.dims]
            u = None
            for it in range(fp_iters):
                previous = [values.copy() for values in phi]
                # ---- spatial problem
                c = self.spatial_coef(fam.A, phi, phi)[..., 0, 0]  # (T, n_g)
                Amat = sum(Kt.combine(c[t]) for t, Kt in enumerate(fam.K_terms))
                d = self.spatial_coef(fam.B, phi, ones)[..., 0, 0]  # (Lt, n_g)
                rhs = np.einsum("lg,lgn->n", d, Fl)
                if len(U):
                    e = self.spatial_coef(fam.A, phi, F)[..., 0, :]  # (T, n_g, M)
                    for t, Kt in enumerate(fam.K_terms):
                        V = e[t] @ U  # (n_g, n)
                        rhs -= Kt.apply_all(V).sum(0)
                u_new = self._pcg(Amat, rhs, x0=None if u is None else u * np.linalg.norm(u))
                nrm = np.linalg.norm(u_new)
                if not np.isfinite(nrm):
                    raise FloatingPointError("nonfinite spatial solution")
                if nrm == 0:
                    # Exit before committing u, including on the second or later fixed point sweep.
                    return finish("zero_spatial_mode")
                u_new = u_new / nrm
                # ---- parameter factors (pointwise closed form)
                KU = self._KU_all(u_new)  # (T, n_g, n)
                q = np.einsum("tgn,n->tg", KU, u_new).reshape(T, *fam.gshape, 1, 1)
                r = (
                    np.einsum("tgn,kn->tgk", KU, U).reshape(T, *fam.gshape, 1, len(U))
                    if len(U)
                    else None
                )
                fl = np.einsum("lgn,n->lg", Fl, u_new).reshape(Lt, *fam.gshape, 1, 1)
                for p in range(P):
                    alpha = self.marg(q, fam.A, phi, phi, p)[:, 0, 0]
                    beta = self.marg(fl, fam.B, phi, ones, p)[:, 0, 0]
                    if r is not None:
                        cross = self.marg(r, fam.A, phi, F, p)[:, 0, :]  # (n_p, M)
                        beta = beta - np.einsum("ik,ki->i", cross, F[p])
                    if not np.isfinite(alpha).all() or not np.isfinite(beta).all() or (alpha <= 0).any():
                        raise ArithmeticError("invalid parameter update")
                    phi[p] = (beta / alpha)[None, :]
                    if not np.isfinite(phi[p]).all():
                        raise FloatingPointError("nonfinite factor")
                    if not np.any(phi[p]):
                        return finish("zero_parameter_mode")
                changes = [
                    float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1.0e-30))
                    for x, y in zip(phi, previous)
                ]
                change = 1.0 if u is None else min(np.linalg.norm(u_new - u), np.linalg.norm(u_new + u))
                u = u_new
                if change < fp_tol:
                    break
            # ---- append mode, extend reduced tensors
            KU = self._KU_all(u)
            qn = np.einsum("tgn,kn->tgk", KU, np.vstack([U, u[None]]))  # (T, n_g, M+1)
            M1 = len(U) + 1
            Qn = np.zeros((T, fam.n_g, M1, M1))
            Qn[:, :, :-1, :-1] = Q
            Qn[:, :, -1, :] = qn
            Qn[:, :, :, -1] = qn
            Q = Qn
            Fv = np.concatenate([Fv, np.einsum("lgn,n->lg", Fl, u)[..., None]], axis=2)
            U = np.vstack([U, u[None]])
            F = [np.vstack([F[p], phi[p]]) for p in range(P)]
            # ---- update all parameter factors with spatial modes fixed
            Qg = Q.reshape(T, *fam.gshape, M1, M1)
            Fg = Fv.reshape(Lt, *fam.gshape, M1, 1)
            for _ in range(update_sweeps):
                for p in range(P):
                    Am = self.marg(Qg, fam.A, F, F, p)  # (n_p, M, M)
                    bm = self.marg(Fg, fam.B, F, ones, p)[..., 0]  # (n_p, M)
                    reg = 1e-12 * np.trace(Am, axis1=1, axis2=2)[:, None, None] * np.eye(M1)
                    F[p] = np.linalg.solve(Am + reg, bm[..., None])[..., 0].T
            energy = 0.5 * self.marg(Qg, fam.A, F, F).sum() - self.marg(Fg, fam.B, F, ones).sum()
            mode_size = np.sqrt(
                abs(self.marg(Qg[..., -1:, -1:], fam.A, [f[-1:] for f in F], [f[-1:] for f in F]).sum())
            )
            if not np.isfinite(energy) or not np.isfinite(mode_size):
                raise ArithmeticError("invalid mode energy")
            if mode_size == 0:
                return finish("zero_mode_energy")
            if e_first is None:
                e_first = mode_size
            h = dict(
                mode=M1,
                energy=float(energy),
                rel_mode=float(mode_size / e_first),
                fp_iters=it + 1,
                time=time.perf_counter() - started - callback_s,
                stop="spatial_tolerance" if change < fp_tol else "fp_limit",
                spatial_change=float(change),
                factor_changes=changes,
                mode_size=float(mode_size),
                spatial_solves=self.n_spatial_solves,
                cg_iters=self.n_cg,
            )
            res.history.append(h)
            res.U, res.F, res.Q, res.Fv = U, F, Q, Fv
            if self.verbose:
                print(
                    f"  mode {M1:2d}  energy {energy:.6e}  |mode|/|first| {h['rel_mode']:.2e}"
                    f"  fp {it + 1}  t {h['time']:.0f}s  cg {self.n_cg}",
                    flush=True,
                )
            if callback is not None:
                before = time.perf_counter()
                callback(res)
                callback_s += time.perf_counter() - before
            if h["rel_mode"] < tol:
                return finish("relative_mode")
        return finish("max_modes")


def fit_offline(product, dims, nominal, *, observer=None, **options):
    """T6. All steps required to construct the PGD model count once. Validation is timed separately."""
    begin = time.perf_counter()
    stiffness, _ = product.assemble(nominal)
    assembled = time.perf_counter()
    lu = sla.splu(stiffness.tocsc(), permc_spec="COLAMD")
    inverse = sla.LinearOperator(stiffness.shape, matvec=lu.solve)
    factored = time.perf_counter()
    family = product.family(dims)
    built = time.perf_counter()
    solver = PGDSolver(family, inverse)
    prepared = time.perf_counter()
    setup = dict(
        assembly_s=assembled - begin,
        lu_s=factored - assembled,
        tabulation_s=built - factored,
        setup_s=prepared - built,
    )

    def report(result):
        result.history[-1]["offline_s"] = sum(setup.values()) + result.history[-1]["time"]
        if observer is not None:
            observer(result, family)

    result = solver.solve(callback=report, **options)
    result.timing.update(setup, offline_s=sum(setup.values()) + result.timing["iterations_s"])
    return result, family
