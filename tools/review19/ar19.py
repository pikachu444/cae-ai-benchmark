"""Real validation inputs, no parameter update. Trace the widened AR node encoder."""

import torch
from adapt19 import TimedShell, conditioned
from ar9 import pair
from gate16 import pilot_jobs
from local16 import data
from shared16 import PARAM_SCALES
from context import V, commit, dump, now, record, sha, table

OUT = V / "out/review19/ar"


def trace(ex, rid):
    (spec,) = [s for s in pilot_jobs(["meshgraphnet_ar"]) if s["ex"] == ex]
    spec["rate"] = 2.5e-5
    t = TimedShell(data(ex), spec, "cpu", {})
    assert rid in t.meta["val"]
    a = t.case(rid)
    truth = a.pop("targets")["displacement"]
    base = a["ar"]
    assert "future" not in base and "vm" not in base
    count = (len(a["time"]) - 1) // 4
    assert len(base["design"]) == 27 and count >= 3
    t.model.requires_grad_(False).eval()
    j = count // 2
    r = conditioned(pair(base, truth, j), j, t.horizon)
    d = r["design"].requires_grad_()
    obj = t.model.training_objective(r, t.cal, noise=torch.zeros_like(r["current"]))
    (grad,) = torch.autograd.grad(obj, d)
    assert torch.isfinite(grad).all() and grad[:-1].norm() > 0 and grad[-1].abs() > 0
    with torch.inference_mode():
        ref = t.model(r, t.cal)
        changes = {}
        for name in ["velocity", "mass", "friction", "clock"]:
            idx = -1 if name == "clock" else list(PARAM_SCALES).index(name)
            changed = d.clone()
            changed[idx] *= 1.1
            delta = t.model(dict(r, design=changed), t.cal) - ref
            changes[name] = float(100 * delta.norm() / ref.norm())
            assert changes[name] > 0
    seen = []

    def hook(_, args):
        z = args[0]
        expected = (4 * (len(seen) + 1) - 1) / t.horizon
        torch.testing.assert_close(z[:, -28:-1], base["design"].expand(len(z), -1))
        torch.testing.assert_close(z[:, -1], z.new_full((len(z),), expected))
        seen.append(float(z[0, -1]))

    handle = t.model.node.register_forward_pre_hook(hook)
    u = t.prediction(a, lambda: None)
    handle.remove()
    assert len(seen) == len(u) == count and torch.isfinite(u).all()
    return dict(
        ex=ex,
        rid=rid,
        steps=count,
        design_grad=float(grad[:-1].norm()),
        time_grad=abs(float(grad[-1])),
        first=seen[0],
        middle=seen[j],
        last=seen[-1],
        **changes,
    )


if __name__ == "__main__":
    from geo19 import EXAMPLES

    torch.set_num_threads(1)
    record(
        OUT,
        dict(
            seed=41,
            training=False,
            probe="untrained, normalized acceleration",
            examples=EXAMPLES,
        ),
    )
    values = []
    for ex, rid in EXAMPLES.items():
        values.append(trace(ex, rid))
        table(OUT / "trace.csv", values)
        print(now(), values[-1], flush=True)
    dump(
        OUT / "verified.json",
        dict(
            at=now(),
            commit=commit(),
            source=sha(__file__),
            adapter=sha(__file__.replace("ar19.py", "adapt19.py")),
            scores=sha(OUT / "trace.csv"),
            count=len(values),
        ),
    )
