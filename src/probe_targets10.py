"""Forward and supervised loss only. Reuse the actual runner with no parameter or state updates."""

from context import V, record, commit, rd, dump, sha
from dynamic10 import Dynamic as Trial
import torch, math, gc
from unittest.mock import patch

if __name__ == "__main__":
    base = V / "out/review9"
    out = V / "out/review10/forward" / commit()[:10]
    policy = rd(V / "conf/decision_v10.json")
    record(
        out,
        dict(
            config=sha(V / "conf/decision_v10.json"),
            labels="train only",
            optimizer_steps=0,
            examples=["E03", "E10"],
        ),
    )
    for name in [
        "meshgraphnet",
        "transolver",
        "figconvunet",
        "lite-5M",
        "lite-29M",
        "geotransolver",
        "meshgraphnet_ar",
    ]:
        ex = "E10" if name in ("meshgraphnet", "transolver", "figconvunet") else "E03"
        t = Trial(
            base / "prepared",
            dict(
                ex=ex,
                model=name,
                role="main",
                updates=8000,
                batch=1,
                seed=41,
                rate=policy["lr"]["anchors"][name],
            ),
            "cpu",
        )
        t.schedules = []
        for opt in t.opts:
            opt.step = lambda: None
        print(name, ex, "begin", flush=True)
        with (
            torch.no_grad(),
            patch.object(torch.Tensor, "backward", lambda *a, **k: None),
        ):
            value = t.update(1)
        assert math.isfinite(value)
        dump(
            out / (name + ".json"),
            dict(name=name, ex=ex, first_loss=value, optimization=False),
        )
        print(name, ex, value, flush=True)
        del t, opt
        gc.collect()
