"""Read-only diagnostic: which nodal forces do no virtual work on the fixed-knot basis?"""

import sys
import torch
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import eigh
from td32 import load, D, IDS, VectorTD
from context import sha, record, rows, table, dump, now, rd


def basis(coords, axes):
    """All tensor-product hats, allowing arbitrary coefficients separately per design."""
    idx = np.zeros((len(coords), 1), int)
    w = np.ones_like(idx, float)
    size = 1
    for x, knots in zip(coords.T, axes, strict=True):
        loc = np.searchsorted(knots, x, side="right").clip(1, len(knots) - 1) - 1
        t = (x - knots[loc]) / (knots[loc + 1] - knots[loc])
        columns = idx * len(knots) + loc[:, None]
        idx = np.concatenate([columns, columns + 1], axis=1)
        w = np.concatenate([w * (1 - t[:, None]), w * t[:, None]], axis=1)
        size *= len(knots)
    return csr_matrix(
        (w.ravel(), idx.ravel(), np.arange(len(x) + 1) * idx.shape[1]),
        shape=(len(x), size),
    )


def outside(B, fields):
    gram = (B.T @ B).toarray()
    d, V = eigh(gram)
    keep = d > d.max() * 1e-12
    C = V[:, keep]
    x = C @ ((C.T @ (B.T @ fields)) / d[keep, None])
    return np.sum((fields - B @ x) ** 2, axis=0), int(keep.sum())


def inspect(ex, arm, xi, cases):
    ckpt = D / ex / (arm + ".pt")
    model = VectorTD(rank=8 if arm == "rank8" else 4)
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert raw["run"] == sha(D / ex / "run.json")
    model.load_state_dict(raw["state"])
    grid = basis(xi.numpy(), [a.knots().detach().numpy() for a in model.axes[:3]])
    residuals = []
    us = []
    for op, mu in cases:
        with torch.no_grad():
            u = model(xi, mu, op.free)
        assert torch.equal(op.free, cases[0][0].free)
        us.append(u.numpy())
        residuals.append(op.residual(u).numpy())
    projected_error = np.zeros(2 * len(cases))
    total = np.zeros_like(projected_error)
    for j, free in enumerate(cases[0][0].free.T.numpy()):
        fields = np.stack([z[free, j] for z in us + residuals], axis=1)
        err, _ = outside(grid[free], fields)
        projected_error += err
        total += np.sum(fields**2, axis=0)
    ratios = np.sqrt(projected_error / total)
    assert ratios[: len(cases)].max() < 1e-6 and np.isfinite(ratios).all()
    return [
        dict(
            ex=ex,
            arm=arm,
            index=i,
            rel_projection_error_u=float(ratios[j]),
            orthogonal_force_pct=100 * float(ratios[len(cases) + j]),
            checkpoint=sha(ckpt),
        )
        for j, i in enumerate(IDS)
    ]


def main():
    folder = D.parent / "projection"
    record(
        folder,
        dict(
            sample=IDS,
            purpose="force decomposition at frozen knots",
            updates=0,
            cutoff=1e-12,
        ),
    )
    results = []
    for ex in ("E8", "E9"):
        assert sha(D / ex / "summary.csv") == rd(D / ex / "finished.json")["summary"]
        xi, cases = load(ex)
        for arm in ("control", "rank8"):
            results.extend(inspect(ex, arm, xi, cases))
            table(folder / "decomposition.csv", results)
            print(now(), ex, arm, flush=True)
    dump(
        folder / "finished.json", dict(at=now(), sha=sha(folder / "decomposition.csv"))
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--fixed-knots"]
    torch.set_num_threads(1)
    main()
