"""Training-only C-HiDeNN benchmarks against the reference physical operator."""

from pathlib import Path
import sys, time, resource
import psutil
import numpy as np
import torch
from context import V, sha, commit, record, rd, dump, now, table

HA = Path.home() / "projects/repos/hidenn-ai"
sys.path.insert(0, str(HA / "src"))
from hidennbench.products import common_chidenn as ch, nonlinear as nl
from tdinputs28 import setup, inputs
from equilibrium30 import reference

D = V / "out/review32/product"


def metrics(u, y, free):
    assert (
        u.shape == y.shape == free.shape and np.isfinite(u).all() and not u[~free].any()
    )
    return dict(
        peak_mm=float(np.linalg.norm(u, axis=1).max()),
        ref_peak_mm=float(np.linalg.norm(y, axis=1).max()),
        free_relative_pct=float(
            100 * np.linalg.norm((u - y)[free]) / np.linalg.norm(y[free])
        ),
        trace_mm=float(np.abs(u[~free]).max()),
        rmse_mm=float(np.mean((u - y)[free] ** 2) ** 0.5),
    )


def run(ex):
    assert ex in ("E8", "E9") and HA in Path(nl.__file__).parents
    torch.set_num_threads(1)
    start = time.monotonic()
    base, params, train = setup(ex)
    key = train[0]
    assert key == ex + "_train_0000"
    op, param, identity = inputs(ex, key, base, params)
    x = op.x.numpy()
    cells = op.tets.numpy()
    free = op.free.numpy()
    root = D / ex / commit()[:10]
    record(
        root,
        dict(
            key=key,
            source=identity,
            settings=ch.SETTINGS,
            solver=commit(HA),
            operator=sha(nl.__file__),
            boundaries=sha(V / "tools/review28/tdinputs28.py"),
            nonlinear=ex == "E9",
            tol=1e-6,
            newton=14,
            split="train",
        ),
    )
    n = int(cells[:, :4].max()) + 1
    print(now(), key, "build", len(x), n, flush=True)
    it = ch.CHiDeNN(ch.Mesh(x[:n], cells[:, :4].copy()), **ch.SETTINGS)
    if ex == "E8":
        u, res = nl.thermal_solution(
            it, x, cells, free, op.lam.numpy(), op.mu.numpy(), op.thermal.numpy()
        )
        previous = rd(V / "out/review30/static/e489083b00/thermal.json")
        assert previous["case"] == key
        info = dict(before_mm=previous["solver"]["fixed_trace_max_mm"], residual=res)
    else:
        conn, p = [z.numpy() for z in op.pressure]
        mu = float(op.mu.flatten()[0])
        lam = float(op.lam.flatten()[0])
        nu = lam / (2 * (mu + lam))
        body = nl.pressure_body(it, x, cells, free, conn, p, 2 * mu * (1 + nu), nu)
        history = []

        def emit(item):
            print(now(), item, flush=True)
            history.append(dict(at=now(), **item))
            table(root / "newton.csv", history)
            if (D.parent / "STOP").exists():
                raise InterruptedError
            while psutil.virtual_memory().available < 2100000000:
                print(now(), "waiting for CPU memory", flush=True)
                time.sleep(30)

        v = body.solve(report=emit)
        u = body.trace @ v
        f = op.load(torch.from_numpy(u)).numpy()
        f0 = op.load(torch.zeros_like(op.x)).numpy()
        force, _ = nl.follower(body.surface, v, False)
        np.testing.assert_allclose(body.trace.T @ f, force, rtol=1e-9, atol=1e-10)
        info = dict(
            residual=history[-1]["ratio"],
            min_J=history[-1]["min_J"],
            updates=len(history) - 1,
            initial_load_N=float(f0[:, 2].sum()),
            follower_N=float(f[:, 2].sum()),
            pressure_check_N=float(np.abs(body.trace.T @ f - force).max()),
        )
    ref, refsha, rz = reference(ex, base, key)
    result = metrics(u, ref.numpy(), free)
    dest = root / "displacement.npz"
    with dest.open("xb") as stream:
        np.savez_compressed(stream, u=u)
    answer = dict(
        key=key,
        **info,
        **result,
        ref_reaction_N=rz,
        ref=refsha,
        pred=sha(dest),
        seconds=time.monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        at=now(),
    )
    dump(root / "check.json", answer)
    print(answer, flush=True)


if __name__ == "__main__":
    assert __debug__
    run(sys.argv[1])
