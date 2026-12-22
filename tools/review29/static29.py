"""Verify the scale actually consumed by both static model branches, train/validation inputs only."""

import torch
from local16 import data
from context import V, rd, sha, dump, commit, now
from nemo8.reference import standard
import inspect
from solid16 import Solid16


def check(ex):
    root = data(ex)
    paths = rd(root / "ready.json")

    def load(k):
        path = root / (k + ".pt")
        assert sha(path) == paths[path.name]
        return torch.load(path, weights_only=True, mmap=True, map_location="cpu")

    m = load(ex)
    train, val = m["train"], m["val"]
    assert set(train).isdisjoint(val)
    assert len(train) == (32 if ex == "09" else 180)
    x = torch.stack([load(i)["parameters"] for i in train])
    v = torch.stack([load(i)["parameters"] for i in val])
    center, spread = m["stats"]["params"]
    assert torch.equal(center, x.mean(0).float())
    assert torch.equal(spread, x.std(0, correction=0).clamp_min(1e-10).float())
    z = standard(x.float(), (center, spread))
    zv = standard(v.float(), (center, spread))
    code = inspect.getsource(Solid16.evaluate)
    assert code.index("design = standard(") < code.index("if self.lite:")
    assert (
        'self.stats["params"]' in code
        and "design=design" in code
        and "mesh,\n                design," in code
    )
    assert torch.isfinite(z).all() and torch.isfinite(zv).all()
    stats = dict(
        ntrain=len(train),
        nval=len(val),
        columns=m["params"],
        avg=z.mean(0).tolist(),
        std=z.std(0, correction=0).tolist(),
        maxabs=z.abs().max().item(),
        valmax=zv.abs().max().item(),
        manifest=sha(root / "ready.json"),
        range=(x.max(0).values - x.min(0).values).tolist(),
    )
    return stats


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {ex: check(ex) for ex in ("09", "E8", "E9")}
    print(
        {
            k: (r["ntrain"], r["nval"], r["maxabs"], r["valmax"], r["std"])
            for k, r in results.items()
        }
    )
    dump(
        V / "out/review29/static.json",
        dict(
            at=now(),
            code=commit(),
            src=sha(__file__),
            stats=results,
            adapter=sha(V / "tools/review16/solid16.py"),
        ),
    )
