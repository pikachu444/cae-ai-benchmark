"""Read-only, no-update construction test. No held-out or validation inputs."""

import torch, sys, gc
from context import V, sha, dump, now, rd, commit
from local16 import data
from injection29 import attach, schedule, signature
from shell29 import Shell16
from timed29 import TimedShell


def dry(p):
    torch.set_num_threads(1)
    result = []
    for r in p["checks"]:
        spec = r["spec"]
        ex = spec["ex"]
        cls = TimedShell if spec["model"] == "meshgraphnet_ar" else Shell16
        t = cls(data(ex), spec, "cpu", {})
        init = signature(t.model)
        assert t.samples == 0 and schedule(t.pool, spec["seed"], 800) == r["order"]
        rid = t.meta["train"][0]
        old = t.case(rid)
        attach(t, r["scales"], "global_z")
        new = t.case(rid)
        assert torch.isfinite(new["params"]).all() and not torch.equal(
            old["params"], new["params"]
        )
        assert torch.equal(old["route"]["shared"], new["route"]["shared"])
        assert torch.equal(new["ar"]["design"], new["params"])
        assert signature(t.model) == init and t.samples == 0
        result.append(dict(spec=spec, init=init, order=r["order"], samples=0))
        print(now(), ex, spec["seed"], spec["model"], init[:8], flush=True)
        del t, old, new
        gc.collect()
    return result


if __name__ == "__main__":
    root = V / "out/review29/dry"
    z = dry(rd(root / "checks.json"))
    assert len(z) == 24
    dump(
        root / "verified.json",
        dict(
            cases=z,
            code=commit(),
            source=sha(__file__),
            at=now(),
            manifest=sha(root / "checks.json"),
        ),
    )
