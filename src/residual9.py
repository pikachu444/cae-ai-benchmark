"""Diagnose residuals of the printed E9 solutions on two training meshes. No new solver runs."""

import torch
from hidennbench.tdgen import product
from context import V, REP, COMP, rd, dump, record, commit, sha
from td_link9 import actual, mechanics, probe


def diagnostic():
    folder = V / "out/review9/td" / commit()[:10]
    base = COMP / "work/stores/E9_housing_press"
    ids = rd(REP / "E9.json")["split"]["train"][:2]
    params = rd(base / "index.json")["params"]
    record(
        folder,
        dict(
            cases=ids,
            split="train",
            deck=True,
            seed=41,
            precision_digits=7,
            td=sha(product.__file__),
            mapping=sha(V / "src/td_link9.py"),
            distribution="uniform in half last printed digit",
            draws=5,
            diagnostic_rank=4,
            steps=12,
        ),
    )
    probe("E9", folder)
    report = []
    for rid in ids:
        op, mu, u = actual("E9", rid, base, params)
        r = op.residual(u)
        free = op.free
        f = op.load(u)
        rng = torch.Generator().manual_seed(41)
        unit = 10 ** (u.abs().clamp_min(1.0e-21).log10().floor() - 6)
        errors = []
        for i in range(5):
            noise = unit * (torch.rand(u.shape, dtype=u.dtype, generator=rng) - 0.5)
            diff = op.residual(u + noise.masked_fill(~free, 0.0)) - r
            errors.append(float(diff[free].norm()))
        row = dict(
            case=rid,
            free_N=float(r[free].norm()),
            delta_rounding_N=errors,
            work_ratio=float((r * u).sum().abs() / (f * u).sum().abs()),
            pressure_N=float(f[:, 2].sum()),
            reaction_N=rd(V / "out/E9_nlgeom_h160" / rid / "verified.json")[
                "reaction_z_N"
            ],
        )
        print(row, flush=True)
        report.append(row)
    dump(folder / "resolution.json", report)


if __name__ == "__main__":
    diagnostic()
