"""Use the product material mesh, CalculiX C3D10 ordering and only training designs. No model ranking."""

import torch, numpy as np, zarr, time
from hidennbench.tdgen import product
from context import COMP, V, REP, H, rd, dump, record, sha, commit
from hidennbench.tdgen.product import Elastic, deck_pressure, VectorTD
from hidennbench.products.chip_package import ChipPackage

D = torch.float64


def mesh_and_design(base, rid, params):
    g = zarr.open_group(str(base / (rid + ".zarr")), mode="r")
    values = np.array([g["params"].attrs[p["name"]] for p in params])
    return (
        g,
        values,
        g["mesh/coords"][:].astype(float),
        g["mesh/tets"][:].astype(np.int64),
    )


def material(ex, base, ids, params):
    """Recover nodal reference and morph directions. Both generator maps are affine in the dimensions.
    No displacements or columns other than dimensions enter this map.
    """
    origin = np.array([4.5, 0.4] if ex == "E8" else [1.0, 2.5, 8.0])
    designs = []
    points = []
    for rid in ids[:8]:
        g, mu, x, conn = mesh_and_design(base, rid, params)
        if not designs:
            ref = conn
        assert np.array_equal(ref, conn)
        designs.append(np.r_[1.0, mu[: len(origin)] - origin])
        points.append(x.flatten())
    assert np.linalg.matrix_rank(designs) == len(origin) + 1
    coeff = np.linalg.lstsq(np.array(designs), np.stack(points), rcond=None)[0]
    errors = []
    for rid in ids:
        _, mu, x, t = mesh_and_design(base, rid, params)
        assert np.array_equal(t, ref)
        model = np.r_[1.0, mu[: len(origin)] - origin] @ coeff
        errors.append(float(np.max(np.abs(model - x.ravel()))))
    if max(errors) > 2.0e-4:
        raise ValueError(("material mapping error mm", max(errors)))
    return torch.from_numpy(coeff[0].reshape(-1, 3)), max(errors)


def actual(ex, rid, base, params):
    g, mu, xyz, conn = mesh_and_design(base, rid, params)
    x = torch.tensor(xyz)
    t = torch.tensor(conn)
    free = torch.ones_like(x, dtype=torch.bool)
    if ex == "E8":
        chip = ChipPackage()
        free.view(-1)[chip.symmetry_dofs(xyz)] = False
        tags = torch.tensor(g["mesh/elem_part"][:]).long()
        if set(tags.tolist()) != {1, 2, 3}:
            raise ValueError("chip materials")
        E = torch.tensor([0.0, mu[2], chip.E_nom[2], mu[4]], dtype=D)[tags]
        nu = torch.tensor([0.0, chip.nu[1], chip.nu[2], chip.nu[3]], dtype=D)[tags]
        eps = torch.tensor([0.0, mu[3], chip.a_nom[2], mu[5]], dtype=D)[tags] * chip.dT
        operator = Elastic(x, t, free, E, nu, thermal=eps)
        reference = torch.tensor(g["fields/displacement"][0], dtype=D)
    else:
        root = V / "out/E9_nlgeom_h160" / rid
        result = rd(root / "verified.json")
        assert (
            result["split"] == "train"
            and sha(root / "u.npz") == result["sha"]
            and sha(root / "job.inp") == result["deck"]
        )
        ref = np.load(root / "u.npz")
        np.testing.assert_allclose(ref["mu"], mu)
        reference = torch.tensor(ref["u"], dtype=D)
        free.fill_(False)
        free.view(-1)[np.load(H / "results/e9_housing_test.npz")["free"]] = True
        # Solver wrote the exact mid-edge coordinates in the input deck. The storage
        # copy has float32 coordinates. Do not introduce a small artificial curvature.
        card = (root / "job.inp").read_text()
        nodes = np.loadtxt(card.splitlines()[3 : 3 + len(x)], delimiter=",")
        assert np.array_equal(nodes[:, 0], np.arange(1, len(x) + 1))
        np.testing.assert_allclose(x.numpy(), nodes[:, 1:], rtol=0, atol=6e-6)
        x = torch.tensor(nodes[:, 1:])
        pressure = deck_pressure(card, t)
        operator = Elastic(
            x,
            t,
            free,
            torch.full((len(t),), float(mu[3]), dtype=D),
            torch.full((len(t),), 0.38, dtype=D),
            pressure=pressure,
        )
    a, b = [np.array([p[k] for p in params]) for k in ("lo", "hi")]
    return operator, torch.tensor((mu - a) / (b - a)), reference


def mechanics(op, reference):
    zero = torch.zeros_like(reference)
    residual = op.residual(reference)
    force = op.load(reference)
    initial = op.residual(zero)
    err = float(residual[op.free].norm() / initial[op.free].norm())
    assert torch.isfinite(residual).all() and reference[~op.free].abs().max() < 1e-6
    return dict(
        nodes=len(reference),
        elements=len(op.tets),
        free=int(op.free.sum()),
        volume_mm3=float(op.dv.sum()),
        min_det=float(op.dv.min() * 24),
        initial_residual_N=float(initial[op.free].norm()),
        reference_residual_N=float(residual[op.free].norm()),
        residual_ratio=err,
        z_force_N=float(force[:, 2].sum()),
        fixed_reaction_z_N=float(residual[:, 2][~op.free[:, 2]].sum()),
        reference_peak_mm=float(reference.norm(dim=-1).max()),
    )


def coupled(op, xi, mu):
    """Local virtual work of the follower load is frozen during each line search, then refreshed.
    Coupling smoke test only. No CCX displacement enters the objective, scale or initialization.
    """
    m = VectorTD()
    lb = torch.optim.LBFGS(
        m.parameters(),
        lr=0.4,
        max_iter=4,
        line_search_fn="strong_wolfe",
        history_size=8,
    )
    base = m(xi, mu, op.free).detach()
    before = [a.knots().detach() for a in m.axes]
    logs = []
    for i in range(3):
        with torch.no_grad():
            ext = op.load(m(xi, mu, op.free))
        lb.state.clear()

        def potential():
            u = m(xi, mu, op.free)
            return op.energy(u) - (ext * u).sum()

        def closure():
            lb.zero_grad()
            y = potential()
            y.backward()
            return y

        with torch.no_grad():
            first = float(potential())
        lb.step(closure)
        with torch.no_grad():
            last = float(potential())
        logs.append([first, last])
        if not np.isfinite(last) or last > first + 1.0e-9:
            raise ValueError("virtual work step")
    u = m(xi, mu, op.free).detach()
    moves = [
        float((a.knots().detach() - b).abs().max()) for a, b in zip(m.axes, before)
    ]
    assert (
        u[~op.free].abs().max() == 0 and (u - base).abs().max() > 0 and min(moves) > 0
    )
    return dict(
        local_potentials_Nmm=logs,
        max_moves=moves,
        peak_mm=float(u.norm(dim=1).max()),
        fixed_error_mm=float(u[~op.free].abs().max()),
        min_J=float(torch.linalg.det(torch.eye(3, dtype=D) + op.deformation(u)).min()),
        solved=False,
    )


def probe(ex, out):
    base = next((COMP / "work/stores").glob(ex + "_*"))
    reg = rd(REP / (ex + ".json"))
    assert sha(base / "index.json") == reg["index_sha256"]
    params = rd(base / "index.json")["params"]
    ids = reg["split"]["train"]
    assert len(ids) == 180 and all("_train_" in rid for rid in ids)
    coords, error = material(ex, base, ids, params)
    xi = (coords - coords.amin(0)) / (coords.amax(0) - coords.amin(0))
    print(ex, "morph max mm", error, flush=True)
    metrics = []
    for rid in ids[:2]:
        op, mu, truth = actual(ex, rid, base, params)
        check = mechanics(op, truth)
        print(rid, check, flush=True)
        metrics.append(dict(case=rid, **check))
    op, mu, _ = actual(ex, ids[0], base, params)
    results = dict(
        material_train=len(ids),
        max_morph_error_mm=error,
        reference_checks=metrics,
        diagnostic=coupled(op, xi, mu),
    )
    dump(out / (ex + ".json"), results)
    print(ex, results["diagnostic"], flush=True)


if __name__ == "__main__":
    folder = V / "out/review9/td" / commit()[:10]
    record(
        folder,
        dict(
            cases=["E8", "E9"],
            axis=[8, 8, 6] + [3] * 6,
            rank=4,
            seed=41,
            lbfgs=4,
            refresh=3,
            split="train",
            commercial=False,
            source=sha(product.__file__),
            index={e: rd(REP / (e + ".json"))["index_sha256"] for e in ["E8", "E9"]},
        ),
    )
    for ex in ("E8", "E9"):
        probe(ex, folder)
