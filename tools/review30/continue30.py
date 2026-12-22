"""Rank-four TD continuation in rescaled optimizer coordinates, training inputs only."""

from td_product9 import VectorTD
import os, sys, time
import numpy as np
import torch
import psutil
from context import V, sha, record, table, commit, now, dump
from tdjoint28 import prepare, forces, work, feasibility, CHECK
from equilibrium30 import D, OLD, compare, passed, stop, weights, R_TOL, U_TOL


class Units(torch.nn.Module):
    """Rescale just the optimizer coordinate of the displacement amplitude, reversible in float64."""

    def forward(self, value):
        return value * 0.001

    def right_inverse(self, value):
        return value / 0.001


def scaled(model):
    torch.nn.utils.parametrize.register_parametrization(model, "amplitude", Units())
    return model


def physical(model):
    plain = VectorTD(rank=model.amplitude.shape[0])
    state = dict(model.state_dict())
    state.pop("parametrizations.amplitude.original")
    state["amplitude"] = model.amplitude.detach()
    plain.load_state_dict(state)
    return plain


def balance(xi, cases, before, after, norm):
    evidence = []
    for j, (op, mu) in enumerate(cases):
        stop()
        with torch.no_grad():
            a = before(xi, mu, op.free)
            b = after(xi, mu, op.free)
        info = compare(op, b, a, norm[j])
        evidence.append(dict(train_index=j, **info, passed=passed(info)))
    return evidence


def advance(model, xi, cases, cfg):
    loads = forces(model, xi, cases)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=cfg["lr"],
        max_iter=cfg["inner"],
        history_size=12,
        line_search_fn="strong_wolfe",
    )
    calls = []

    def closure():
        stop()
        if psutil.virtual_memory().available < 1_500_000_000:
            raise RuntimeError("low memory")
        value = work(model, xi, cases, loads, True)
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        calls.append(float(value))
        print(now(), "eval", len(calls), float(value), flush=True)
        return value

    optimizer.step(closure)
    end = float(work(model, xi, cases, loads, False))
    assert end <= calls[0] + 1.0e-9
    return dict(
        start_Nmm=calls[0],
        end_Nmm=end,
        calls=len(calls),
        iterations=optimizer.state[next(iter(model.parameters()))]["n_iter"],
    )


def inspect_round(ex, folder, cfg):
    model = scaled(weights(ex, 3))
    xi, cases = prepare(ex)
    with torch.no_grad():
        assert len(cases) == 180
    norm = []
    for op, mu in cases:
        stop()
        norm.append(float(op.residual(torch.zeros_like(op.x))[op.free].norm()))
    events = []
    path = folder / ex
    path.mkdir()
    for i in range(cfg["outer"]):
        stop()
        before = physical(model)
        start = time.monotonic()
        stats = advance(model, xi, cases, cfg)
        after = physical(model)
        checks = balance(xi, cases, before, after, norm)
        summary = feasibility(after, xi, cases)
        detail = path / f"check{i + 1}.csv"
        table(detail, checks)
        dest = path / f"weights{i + 1}.pt"
        tmp = dest.with_suffix(".partial")
        torch.save(
            dict(
                state=after.state_dict(),
                config=sha(folder / "run.json"),
                ex=ex,
                outer=i + 1,
            ),
            tmp,
        )
        os.replace(tmp, dest)
        events.append(
            dict(
                at=now(),
                cycle=i + 1,
                **stats,
                **summary,
                passed=sum(x["passed"] for x in checks),
                median_r=float(np.median([x["r_ratio"] for x in checks])),
                median_change=float(np.median([x["delta"] for x in checks])),
                checkpoint=sha(dest),
                details=sha(detail),
                seconds=time.monotonic() - start,
            )
        )
        table(path / "work.csv", events)
        print(ex, events[-1], flush=True)
        if events[-1]["passed"] == 180:
            break
    dump(
        path / "finished.json",
        dict(
            at=now(),
            converged=events[-1]["passed"] == 180,
            work=sha(path / "work.csv"),
            scored=False,
        ),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["E8"], ["E9"])
    ex = sys.argv[1]
    torch.set_num_threads(1)
    root = D / "continuation" / ex
    assert not list(root.glob("*/run.json"))
    cfg = dict(
        ex=ex,
        source=sha(OLD / ex / "refresh-3.pt"),
        training=sha(CHECK / (ex + ".pt")),
        rank=4,
        labels=False,
        inner=10,
        outer=6,
        lr=0.8,
        amplitude_unit=0.001,
        residual=R_TOL,
        change=U_TOL,
        inputs=sha(V / "tools/review28/tdjoint28.py"),
        balance=sha(V / "tools/review30/equilibrium30.py"),
    )
    folder = root / commit()[:10]
    record(folder, cfg)
    inspect_round(ex, folder, cfg)
