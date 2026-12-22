"""Apply the existing three-by-four TD mechanics check to a single shared solution over 180 designs.
Physics-only feasibility, not a reported predictive model. No label or test archive is loaded.
"""

import gc, time, sys, math, os
import torch, psutil
from context import V, sha, record, commit, rd, rows, now, dump, table
from tdinputs28 import OUT, setup, inputs
from td_product9 import VectorTD

CHECK = OUT / "96c947e82b"
RUN = OUT.parent / "td_joint"
STOP = RUN / "STOP"


def guard():
    if STOP.exists():
        raise InterruptedError("STOP before next design")


def prepare(ex):
    proof = rd(CHECK / "complete.json")
    metadata = CHECK / (ex + ".json")
    assert proof["checks"][ex] == sha(metadata)
    detail = rd(metadata)
    assert detail["checks"] == sha(CHECK / (ex + ".csv")) and detail["material"] == sha(
        CHECK / (ex + ".pt")
    )
    batch = torch.load(CHECK / (ex + ".pt"), weights_only=True, map_location="cpu")
    base, params, train = setup(ex)
    audit = rows(CHECK / (ex + ".csv"))
    assert batch["ids"] == train == [r["key"] for r in audit]
    assert len(train) == 180
    cases = []
    for k, r in zip(train, audit, strict=True):
        guard()
        if psutil.virtual_memory().available < 2_100_000_000:
            raise RuntimeError("insufficient Oracle memory for resident quadrature")
        op, mu, identity = inputs(ex, k, base, params)
        assert identity == r["source"]
        if cases:
            first = cases[0][0]
            assert torch.equal(op.free, first.free) and torch.equal(op.tets, first.tets)
            op.tets = first.tets
            op.free = first.free
        cases.append((op, mu))
    return batch["xi"], cases


@torch.no_grad()
def forces(model, xi, designs):
    return [
        op.load(model(xi, mu, op.free)) if op.pressure is not None else None
        for op, mu in designs
    ]


def work(model, xi, cases, loads, backward):
    assert len(cases) == len(loads) > 0
    if backward:
        model.zero_grad(set_to_none=True)
    total = 0.0
    with torch.set_grad_enabled(backward):
        for (op, mu), load in zip(cases, loads, strict=True):
            guard()
            u = model(xi, mu, op.free)
            v = op.energy(u)
            if load is not None:
                assert not load.requires_grad
                v = v - (load * u).sum()
            v = v / len(cases)
            assert torch.isfinite(v)
            if backward:
                v.backward()
            total += float(v.detach())
    return torch.tensor(total, dtype=torch.float64)


@torch.no_grad()
def feasibility(model, xi, cases):
    minimum = math.inf
    maximum = 0.0
    for op, mu in cases:
        guard()
        u = model(xi, mu, op.free)
        assert torch.isfinite(u).all() and torch.all(u[~op.free] == 0)
        jac = torch.linalg.det(torch.eye(3, dtype=u.dtype) + op.deformation(u))
        assert torch.isfinite(jac).all() and jac.min() > 0
        minimum = min(minimum, float(jac.min()))
        maximum = max(maximum, float(u.norm(dim=1).max()))
    return dict(min_J=minimum, peak_train_mm=maximum)


def run(ex, folder, cfg):
    out = folder / ex
    out.mkdir()
    started = time.perf_counter()
    xi, cases = prepare(ex)
    model = VectorTD(rank=cfg["rank"], seed=cfg["seed"])
    init = [a.knots().detach() for a in model.axes]
    events = []
    for cycle in range(cfg["refresh"]):
        loads = forces(model, xi, cases)
        opt = torch.optim.LBFGS(
            model.parameters(),
            lr=cfg["lr"],
            max_iter=cfg["inner"],
            history_size=8,
            line_search_fn="strong_wolfe",
        )
        losses = []

        def closure():
            y = work(model, xi, cases, loads, True)
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
            losses.append(float(y))
            print(
                now(),
                ex,
                "refresh",
                cycle + 1,
                "calls",
                len(losses),
                float(y),
                flush=True,
            )
            return y

        opt.step(closure)
        end = float(work(model, xi, cases, loads, False))
        assert end <= losses[0] + 1e-9
        state = opt.state[next(iter(model.parameters()))]
        moves = [
            float((a.knots().detach() - b).abs().max())
            for a, b in zip(model.axes, init, strict=True)
        ]
        quality = feasibility(model, xi, cases)
        patch = out / f"refresh-{cycle + 1}.pt"
        temp = patch.with_suffix(".partial")
        torch.save(
            dict(
                state=model.state_dict(),
                config=sha(folder / "run.json"),
                cycle=cycle + 1,
                ex=ex,
            ),
            temp,
        )
        os.replace(temp, patch)
        events.append(
            dict(
                cycle=cycle + 1,
                initial_Nmm=losses[0],
                final_Nmm=end,
                iterations=state["n_iter"],
                calls=len(losses),
                min_axis_motion=min(moves),
                seconds=time.perf_counter() - started,
                process_rss_bytes=psutil.Process().memory_info().rss,
                checkpoint=sha(patch),
                **quality,
            )
        )
        table(out / "work.csv", events)
        print(now(), ex, "checked cycle", cycle + 1, flush=True)
    dump(
        out / "complete.json",
        dict(
            at=now(),
            designs=len(cases),
            work=sha(out / "work.csv"),
            iterations=sum(x["iterations"] for x in events),
            solved=False,
            scored=False,
        ),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--diagnostic"]
    torch.set_num_threads(1)
    root = RUN / commit()[:10]
    assert not list(RUN.glob("*/run.json"))
    cfg = dict(
        split="train",
        n=180,
        rank=4,
        seed=41,
        lr=0.4,
        inner=4,
        refresh=3,
        solver="LBFGS",
        labels=False,
        train_receipt=sha(CHECK / "complete.json"),
        preparation=sha(V / "tools/review28/tdinputs28.py"),
        implementation={
            n: sha(V / "src" / n)
            for n in ("td_axis8.py", "td_link9.py", "td_product9.py")
        },
    )
    record(root, cfg)
    for e in ("E8", "E9"):
        run(e, root, cfg)
        gc.collect()
