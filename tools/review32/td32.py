"""Frozen OFAT probes on four training inputs. They cannot qualify a 180-design model."""

import sys, time
import numpy as np
import torch
from tdinputs28 import setup, inputs
from tdjoint28 import work, forces, feasibility, CHECK, VectorTD
from equilibrium30 import stop, compare, passed, R_TOL, U_TOL
from continue30 import scaled, physical, advance
from context import V, now, record, sha, dump, table, rows, rd

D = V / "out/review32/td"
IDS = (0, 45, 90, 135)
ARMS = ("control", "rank8", "seed42", "adam", "unit1")


def make(arm):
    assert arm in ARMS
    base = VectorTD(rank=4, seed=42 if arm == "seed42" else 41)
    if arm == "rank8":
        extended = VectorTD(rank=8, seed=41)
        with torch.no_grad():
            for a, b in zip(base.axes, extended.axes, strict=True):
                b.coefficients[:, :12].copy_(a.coefficients)
                b.ends[:, :12].copy_(a.ends)
                b.log_width.copy_(a.log_width)
            extended.amplitude.zero_()
            extended.amplitude[:4].copy_(base.amplitude)
        base = extended
    return base if arm == "unit1" else scaled(base)


def snapshot(model, arm):
    if arm != "unit1":
        return physical(model)
    import copy

    return copy.deepcopy(model)


def adam(model, xi, cases):
    loads = forces(model, xi, cases)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(8):
        stop()
        work(model, xi, cases, loads, True)
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        opt.step()
    return dict(calls=8, iterations=8)


def load(ex):
    file = CHECK / (ex + ".pt")
    assert rd(CHECK / (ex + ".json"))["material"] == sha(file)
    basis = torch.load(file, weights_only=True, map_location="cpu")
    root, params, train = setup(ex)
    assert train == basis["ids"]
    cases = []
    audit = rows(CHECK / (ex + ".csv"))
    for i in IDS:
        op, mu, key = inputs(ex, train[i], root, params)
        assert key == audit[i]["source"]
        cases.append((op, mu))
    return basis["xi"], cases


def probe(ex):
    out = D / ex
    budget = V / "docs/BUDGET32.md"
    record(
        out,
        dict(
            budget=sha(budget),
            designs=IDS,
            arms=ARMS,
            inner=8,
            outer=2,
            rank=4,
            seed=41,
            lr=0.8,
            adam_lr=0.001,
            residual=R_TOL,
            change=U_TOL,
            training=sha(CHECK / (ex + ".pt")),
            implementation=sha(V / "tools/review30/continue30.py"),
        ),
    )
    xi, cases = load(ex)
    norm = [
        float(op.residual(torch.zeros_like(op.x))[op.free].norm()) for op, _ in cases
    ]
    details = []
    summaries = []
    for arm in ARMS:
        model = make(arm)
        for cycle in range(3):
            stop()
            start = time.monotonic()
            before = snapshot(model, arm)
            stats = dict(iterations=0, calls=0)
            if cycle:
                stats = (
                    adam(model, xi, cases)
                    if arm == "adam"
                    else advance(model, xi, cases, dict(lr=0.8, inner=8))
                )
            after = snapshot(model, arm)
            current = []
            for j, (op, mu) in enumerate(cases):
                with torch.no_grad():
                    a = before(xi, mu, op.free)
                    b = after(xi, mu, op.free)
                info = compare(op, b, a, norm[j])
                if not cycle:
                    info["delta"] = None
                item = dict(
                    ex=ex,
                    arm=arm,
                    cycle=cycle,
                    train_index=IDS[j],
                    passed=bool(cycle and passed(info)),
                    **info,
                )
                details.append(item)
                current.append(item)
            status = dict(
                ex=ex,
                arm=arm,
                cycle=cycle,
                iterations=stats["iterations"],
                calls=stats["calls"],
                median_r=float(np.median([r["r_ratio"] for r in current])),
                median_change=float(np.median([r["delta"] for r in current]))
                if cycle
                else None,
                passed=sum(x["passed"] for x in current),
                **feasibility(after, xi, cases),
                seconds=time.monotonic() - start,
            )
            summaries.append(status)
            print(now(), status, flush=True)
            table(out / "details.csv", details)
            table(out / "summary.csv", summaries)
        torch.save(
            dict(arm=arm, run=sha(out / "run.json"), state=after.state_dict()),
            out / (arm + ".pt"),
        )
    assert sum(r["iterations"] for r in summaries) <= 80
    dump(
        out / "finished.json",
        dict(
            at=now(), summary=sha(out / "summary.csv"), details=sha(out / "details.csv")
        ),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--diagnose"]
    torch.set_num_threads(1)
    for ex in ("E8", "E9"):
        probe(ex)
