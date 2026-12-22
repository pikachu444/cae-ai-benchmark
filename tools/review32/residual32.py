"""Postprocess the frozen last TD stage. No optimizer, label or trial change."""

import sys
from context import record, sha, rows, rd, table, dump, now
from check32 import D, PRIOR, checked
from td32 import CHECK, VectorTD, torch, setup, inputs, np
from subspace32 import basis, outside

ROOT = D / "final_residual"


def decompose(B, free, R):
    denom = np.zeros(len(R))
    err = np.zeros(len(R))
    for axis in range(3):
        use = free[:, axis]
        f = R[:, use, axis].T
        part, _ = outside(B[use], f)
        err += part
        denom += np.sum(f**2, axis=0)
    assert np.all((err >= 0) & (err <= denom * (1 + 1e-8)))
    return np.sqrt(denom), np.sqrt(err / denom)


def inspect(ex):
    (root,) = list((PRIOR / ex).glob("*/" + ex))
    last = checked(root, "work.csv", "work")[-1]
    assert (
        int(last["cycle"]) == 6
        and sha(root / "weights6.pt") == last["checkpoint"]
        and sha(root / "check6.csv") == last["details"]
    )
    report = rows(root / "check6.csv")
    xi = torch.load(CHECK / (ex + ".pt"), weights_only=True, map_location="cpu")["xi"]
    model = VectorTD()
    snap = torch.load(root / "weights6.pt", weights_only=True, map_location="cpu")
    assert snap["config"] == sha(root.parent / "run.json")
    model.load_state_dict(snap["state"])
    grid = basis(xi.numpy(), [a.knots().detach().numpy() for a in model.axes[:3]])
    base, params, train = setup(ex)
    previous = rows(CHECK / (ex + ".csv"))
    R = np.zeros((180, len(xi), 3))
    assert len(report) == len(train) == len(previous) == len(R)
    for i, key in enumerate(train):
        if (D / "STOP").exists():
            raise InterruptedError
        op, mu, state = inputs(ex, key, base, params)
        assert previous[i]["key"] == key and previous[i]["source"] == state
        if i == 0:
            free = op.free.numpy().copy()
        assert np.array_equal(op.free.numpy(), free)
        with torch.no_grad():
            u = model(xi, mu, op.free)
        R[i] = op.residual(u).numpy()
        assert int(report[i]["train_index"]) == i
    magnitude, fraction = decompose(grid, free, R)
    np.testing.assert_allclose(magnitude, [float(x["r_N"]) for x in report], rtol=1e-8)
    table(
        ROOT / (ex + ".csv"),
        [
            dict(
                train=k,
                force_N=a,
                outside_norm_pct=100 * b,
                inside_norm_pct=100 * np.sqrt(max(0, 1 - b * b)),
            )
            for k, a, b in zip(train, magnitude, fraction, strict=True)
        ],
    )
    print(ex, now(), np.percentile(fraction, [0, 50, 100]), flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--verify"]
    torch.set_num_threads(1)
    record(
        ROOT,
        dict(
            stage=6,
            updates=0,
            basis="all tensor hats at fixed final spatial knots",
            projection=sha(D.parents[1] / "tools/review32/subspace32.py"),
        ),
    )
    for ex in ("E8", "E9"):
        inspect(ex)
    dump(
        ROOT / "finished.json",
        dict(at=now(), hashes={ex: sha(ROOT / (ex + ".csv")) for ex in ("E8", "E9")}),
    )
