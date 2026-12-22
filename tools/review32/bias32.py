"""Measure systematic underprediction on archived validation fields. No calibration or new solve."""

import sys
import numpy as np
from validation32 import D, POINT, setup, inputs, truth
from check32 import checked
from context import sha, rd, table, dump, record, now


def split_error(u, y):
    # Decompose the error in the reference direction and its orthogonal complement.
    ss = float(y @ y)
    if ss <= 0:
        raise ValueError("zero reference")
    alpha = float((u @ y) / ss)
    orthogonal = u - alpha * y
    residual = float(np.linalg.norm(orthogonal) / np.sqrt(ss))
    ratio = np.hypot(alpha - 1, residual)
    np.testing.assert_allclose(ratio, np.linalg.norm(u - y) / np.sqrt(ss), rtol=1e-10)
    return alpha, residual, ratio


def analyze(ex):
    base, params, train = setup(ex)
    root = D / ex
    cases = checked(root, "metrics.csv")
    metadata = rd(root / "run.json")["config"]
    assert len(cases) == 20 and metadata["val"] == [r["key"] for r in cases]
    op, _, _ = inputs(ex, train[0], base, params)
    keep = op.free.numpy()
    answer = []
    for r in cases:
        key = r["key"]
        assert key not in train
        src = root / key / "prediction.npz"
        assert r["status"] == "ok" and sha(src) == r["pred"]
        u = np.load(src)["u"]
        y = truth(ex, base, key)
        assert not u[~keep].any() and not y[~keep].any()
        a, b, e = split_error(u[keep], y[keep])
        point = POINT[ex]
        np.testing.assert_allclose(
            [100 * e, u[point, 2], abs(u[point, 2] - y[point, 2])],
            [
                float(r[k])
                for k in ("solver_rel_pct", "solver_point_mm", "solver_point_abs_mm")
            ],
            atol=1e-10,
        )
        answer.append(
            dict(
                ex=ex,
                key=key,
                field_projection=a,
                orthogonal_pct=100 * b,
                relative_pct=100 * e,
                ref_z_mm=y[point, 2],
                model_z_mm=u[point, 2],
                node_z_mm=r["matched_point_mm"],
                worse_than_mean=100 * e >= float(r["matched_rel_pct"]),
                smaller_magnitude=abs(u[point, 2]) < abs(y[point, 2]),
            )
        )
    return answer


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--validate"]
    dest = D.parent / "bias"
    record(
        dest,
        dict(
            source=[sha(D / ex / "metrics.csv") for ex in POINT],
            purpose="read_only_projection",
            updates=0,
        ),
    )
    for ex in POINT:
        data = analyze(ex)
        table(dest / (ex + ".csv"), data)
        print(
            ex,
            sum(r["smaller_magnitude"] for r in data),
            sum(r["worse_than_mean"] for r in data),
            np.percentile([r["field_projection"] for r in data], [0, 50, 100]),
            np.median([r["orthogonal_pct"] for r in data]),
        )
    dump(
        dest / "finished.json",
        dict(at=now(), hashes={ex: sha(dest / (ex + ".csv")) for ex in POINT}),
    )
