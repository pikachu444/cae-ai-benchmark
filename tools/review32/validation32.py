"""Frozen static engineering check. Inputs are restricted to train and validation lists."""

import sys, time, traceback, gc
from product32 import (
    V,
    HA,
    setup,
    inputs,
    reference,
    metrics,
    torch,
    ch,
    nl,
    psutil,
    np,
)
from context import REP, sha, commit, record, rd, table, rows, dump, now
from tdinputs28 import free_dofs
from td_product9 import deck_pressure, traction
from td_link9 import mesh_and_design

D = V / "out/review32/validation"
SOURCE = V / "out/review32/product"
POINT = {"E8": 17, "E9": 21064}


def score(u, y, free, index):
    a = metrics(u, y, free)
    assert free[index, 2]
    return dict(
        rel_pct=a["free_relative_pct"],
        rmse_mm=a["rmse_mm"],
        point_abs_mm=abs(float((u - y)[index, 2])),
        point_mm=float(u[index, 2]),
        peak_mm=a["peak_mm"],
        fixed_mm=a["trace_mm"],
    )


def compare(u, y, free, index, nodal):
    assert u.shape == nodal.shape == y.shape
    train = np.zeros_like(y)
    for j in range(3):
        train[free[:, j], j] = nodal[free[:, j], j].mean()
    result = {}
    for name, pred in (
        ("solver", u),
        ("zero", np.zeros_like(y)),
        ("train", train),
        ("matched", nodal),
    ):
        result.update(
            {name + "_" + k: v for k, v in score(pred, y, free, index).items()}
        )
    return result


def baseline(ex, base, params, train):
    op, _, _ = inputs(ex, train[0], base, params)
    free = op.free.numpy()
    cells = op.tets.numpy()
    nodal = np.zeros_like(op.x.numpy())
    audit = rows(V / "out/review30/equilibrium/ff87ca57f5" / (ex + ".csv"))
    assert [r["key"] for r in audit] == train
    for key, r in zip(train, audit, strict=True):
        y, digest, _ = reference(ex, base, key)
        assert digest == r["ref"]
        # tdjoint28 also requires a common mask and connectivity across the 180.
        g, _, _, c = mesh_and_design(base, key, params)
        assert np.array_equal(c, cells)
        nodal += y.numpy()
    assert not np.any(nodal[~free])
    return cells, free, nodal


def data(ex, base, params, key, cells, fixed_mask):
    assert key in rd(REP / (ex + ".json"))["split"]["val"]
    g, mu, x, c = mesh_and_design(base, key, params)
    assert np.array_equal(c, cells)
    if ex == "E8":
        chip = ch.ChipPackage()
        free = np.ones_like(x, dtype=bool)
        free.flat[chip.symmetry_dofs(x)] = False
        tags = g["mesh/elem_part"][:].astype(int)
        assert set(tags) == {1, 2, 3}
        E = np.array([0, mu[2], chip.E_nom[2], mu[4]])[tags]
        nu = np.array([0, chip.nu[1], chip.nu[2], chip.nu[3]])[tags]
        thermal = np.array([0, mu[3], chip.a_nom[2], mu[5]])[tags] * chip.dT
        args = (*ch.lame(E, nu), thermal)
    else:
        path = V / "out/E9_nlgeom_h160" / key
        info = rd(path / "verified.json")
        assert (
            info["split"] == "val"
            and info["case"] == key
            and sha(path / "job.inp") == info["deck"]
        )
        text = (path / "job.inp").read_text()
        free = free_dofs(text, len(x)).numpy()
        xyz = np.loadtxt(
            text.split("*NODE, NSET=NALL\n")[1].split("*")[0].splitlines(),
            delimiter=",",
        )
        np.testing.assert_array_equal(xyz[:, 0], np.arange(1, len(x) + 1))
        np.testing.assert_allclose(x, xyz[:, 1:], rtol=0, atol=6e-6)
        x = xyz[:, 1:].copy()
        elem = np.loadtxt(
            text.split("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")[1]
            .split("*")[0]
            .splitlines(),
            dtype=np.int64,
            delimiter=",",
        )
        assert np.array_equal(elem[:, 1:] - 1, cells)
        E, nu = map(float, text.split("*ELASTIC\n")[1].splitlines()[0].split(","))
        np.testing.assert_allclose([E, nu], [mu[3], 0.38])
        conn, pressure = deck_pressure(text, torch.tensor(cells))
        args = (conn.numpy(), pressure.numpy(), E, nu)
    assert np.array_equal(free, fixed_mask)
    return x, args


def truth(ex, base, key):
    assert key in rd(REP / (ex + ".json"))["split"]["val"]
    if ex == "E9":
        path = V / "out/E9_nlgeom_h160" / key
        assert sha(path / "u.npz") == rd(path / "verified.json")["sha"]
        return np.load(path / "u.npz")["u"]
    import zarr

    g = zarr.open_group(str(base / (key + ".zarr")), mode="r")
    return g["fields/displacement"][0].astype(float)


def solve(ex, x, cells, free, args, root):
    mesh = ch.Mesh(x[: cells[:, :4].max() + 1], cells[:, :4].copy())
    it = ch.CHiDeNN(mesh, **ch.SETTINGS)
    if ex == "E8":
        u, r = nl.thermal_solution(it, x, cells, free, *args)
        return u, dict(residual=r)
    body = nl.pressure_body(it, x, cells, free, *args)
    events = []

    def log(stats):
        events.append(dict(at=now(), **stats))
        table(root / "newton.csv", events)
        if (D.parent / "STOP").exists():
            raise InterruptedError

    v = body.solve(report=log)
    u = body.trace @ v
    f = traction(
        torch.tensor(x + u), torch.tensor(args[0]), torch.tensor(args[1])
    ).numpy()
    reduced, _ = nl.follower(body.surface, v, False)
    check = float(np.max(abs(body.trace.T @ f - reduced)))
    assert check < 1e-9
    return u, dict(
        residual=events[-1]["ratio"],
        min_J=events[-1]["min_J"],
        updates=len(events) - 1,
        follower_z_N=float(f[:, 2].sum()),
        load_check_N=check,
    )


def run(ex):
    root = D / ex
    base, params, train = setup(ex)
    val = rd(REP / (ex + ".json"))["split"]["val"]
    assert len(val) == len(set(val)) == 20 and not set(val) & set(train)
    cfg = dict(
        ex=ex,
        solver=commit(HA),
        operator=sha(nl.__file__),
        settings=ch.SETTINGS,
        train=train,
        val=val,
        index=POINT[ex],
        tol=1e-6,
        limit=14,
        bootstrap_seed=41,
    )
    record(root, cfg)
    cells, free, total = baseline(ex, base, params, train)
    (first,) = list((SOURCE / ex).glob("*/check.json"))
    check = rd(first)
    assert (
        check["key"] == train[0]
        and sha(first.parent / "displacement.npz") == check["pred"]
    )
    u = np.load(first.parent / "displacement.npz")["u"]
    y = reference(ex, base, train[0])[0].numpy()
    table(
        root / "smoke.csv",
        [dict(key=train[0], **compare(u, y, free, POINT[ex], (total - y) / 179))],
    )
    results = []
    for key in val:
        gc.collect()
        if (D.parent / "STOP").exists():
            raise InterruptedError
        while psutil.virtual_memory().available < 2250000000:
            time.sleep(20)
        folder = root / key
        record(folder, dict(batch=sha(root / "run.json"), key=key))
        start = time.monotonic()
        print(now(), key, "start", flush=True)
        x, args = data(ex, base, params, key, cells, free)
        try:
            u, info = solve(ex, x, cells, free, args, folder)
        except (ValueError, ArithmeticError) as exc:
            traceback.print_exc()
            item = dict(key=key, status="failed", reason=str(exc)[:150])
        else:
            with (folder / "prediction.npz").open("xb") as f:
                np.savez_compressed(f, u=u)
            y = truth(ex, base, key)
            item = dict(
                key=key,
                status="ok",
                pred=sha(folder / "prediction.npz"),
                **info,
                **compare(u, y, free, POINT[ex], total / 180),
            )
        results.append(dict(**item, seconds=time.monotonic() - start, at=now()))
        table(root / "metrics.csv", results)
        print(now(), key, item["status"], item.get("solver_rel_pct"), flush=True)
    dump(root / "finished.json", dict(at=now(), sha=sha(root / "metrics.csv")))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1] in POINT
    torch.set_num_threads(1)
    run(sys.argv[1])
