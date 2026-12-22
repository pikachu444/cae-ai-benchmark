"""Decompose the original 40 validation fields in their own constrained trial spaces.

This is post-processing only. Neither a stiffness update nor a solve of the
original boundary value problem is performed. No projected field is used for scoring.
"""

import sys
from context import sha, rd, record, dump, now, table, commit, rows
from space33 import HA, ch, np, decompose
from validation32 import D as ARCHIVE, POINT, data, inputs, setup, truth, torch

OUT = ARCHIVE.parents[1] / "review33/points"


def report(values):
    if not values:
        raise ValueError("empty")
    target, outside, inside = (
        np.array([r[name] for r in values])
        for name in ("shortfall_mm", "outside_mm", "inside_mm")
    )
    np.testing.assert_allclose(target, outside + inside, rtol=0, atol=1e-11)
    return dict(
        n=len(values),
        under=int((target > 0).sum()),
        outside_positive=int((outside > 0).sum()),
        inside_positive=int((inside > 0).sum()),
        outside_larger=int((abs(outside) > abs(inside)).sum()),
        mean_mm=[float(v.mean()) for v in (target, outside, inside)],
        orthogonal_pct=np.percentile(
            [r["orthogonal_pct"] for r in values], [0, 50, 100]
        ).tolist(),
        interface_pct=[
            float(np.mean([r[k] for r in values]))
            for k in ("interface_volume_pct", "interface_error_pct")
        ],
        closure=max(r["closure"] for r in values),
        residual=max(r["solve_residual"] for r in values),
    )


def validation(ex):
    src = ARCHIVE / ex
    root = OUT / ex
    cfg = rd(src / "run.json")["config"]
    source = src / "metrics.csv"
    assert sha(source) == rd(src / "finished.json")["sha"]
    cases = rows(source)
    base, params, train = setup(ex)
    assert len(cases) == 20 and cfg["val"] == [r["key"] for r in cases]
    assert not set(train).intersection(cfg["val"]) and cfg["train"] == train
    assert cfg["settings"] == ch.SETTINGS
    op, _, _ = inputs(ex, train[0], base, params)
    free = op.free.numpy()
    cells = op.tets.numpy()
    point = POINT[ex]
    if not (root / "run.json").exists():
        record(
            root,
            dict(
                solver=commit(HA),
                original=cfg["solver"],
                source=sha(source),
                index=point,
                split="val",
                settings=cfg["settings"],
                projection=sha(__file__.replace("point33.py", "space33.py")),
                updates=0,
            ),
        )
    batch = sha(root / "run.json")
    assert rd(root / "run.json")["config"]["source"] == sha(source)
    result = []
    for line in cases:
        k = line["key"]
        path = src / k / "prediction.npz"
        assert line["status"] == "ok" and sha(path) == line["pred"]
        target = root / (k + ".json")
        if not target.exists():
            print(now(), k, "reading saved fields")
            u = np.load(path)["u"]
            y = truth(ex, base, k)
            assert not u[~free].any() and not y[~free].any()
            x, args = data(ex, base, params, k, cells, free)
            if ex == "E8":
                lam, mu, _ = args
            else:
                E, nu = args[-2:]
                lam, mu = ch.lame(
                    np.full(len(cells), float(E)), np.full(len(cells), float(nu))
                )
            tags = np.unique(lam, return_inverse=True)[1].reshape(-1)
            diag = decompose(
                x, cells, free, lam, mu, y, u, tags, ex == "E9", point=point
            )
            dump(target, dict(key=k, batch=batch, pred=sha(path), at=now(), **diag))
        d = rd(target)
        assert d["key"] == k and d["pred"] == line["pred"] and d["batch"] == batch
        np.testing.assert_allclose(
            [d["relative_L2"], d["shortfall_mm"]],
            [float(line["solver_rel_pct"]), float(line["solver_point_abs_mm"])],
            atol=1e-9,
            rtol=0,
        )
        result.append(d)
    summary = report(result)
    if not (root / "finished.json").exists():
        table(root / "results.csv", result)
        dump(
            root / "finished.json",
            dict(sha=sha(root / "results.csv"), at=now(), summary=summary),
        )
    assert rd(root / "finished.json")["sha"] == sha(root / "results.csv")
    assert summary == rd(root / "finished.json")["summary"]
    print(ex, summary)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["E8"], ["E9"])
    torch.set_num_threads(1)
    validation(sys.argv[1])
