"""Training-only design calibration. One vector per physical design, independent of horizon."""

from pathlib import Path
import torch
from context import V, rd, sha, dump, now, commit
from local16 import data, design
from dynamic10 import load_case
from shared16 import attach, vector_names
from injection29 import feature

D = V / "out/review29/calibration"
EXAMPLES = tuple(f"E{i:02d}" for i in range(1, 11)) + ("01", "02")


def fit(samples):
    x = torch.stack(samples).double()
    assert x.ndim == 2 and len(samples) > 1 and torch.isfinite(x).all()
    varying = x.amax(0) - x.amin(0) > 1e-5
    sigma = (x.var(0, correction=0) + 1e-8).sqrt()
    return dict(center=x.mean(0).tolist(), scale=sigma.tolist(), mask=varying.tolist())


def train_ids(meta, split):
    train = meta["train"]
    assert train == split["train"] and meta["val"] == split["val"]
    assert len(train) == len(set(train)) and set(train).isdisjoint(meta["val"])
    return train


def calibrate(ex):
    assert ex in EXAMPLES
    root = data(ex)
    info = rd(root / "ready.json")
    meta = rd(root / f"{ex}.json")
    index = root / f"{ex}.pt"
    assert sha(index) == info[index.name]
    split = torch.load(index, map_location="cpu", weights_only=True)
    ids = train_ids(meta, split)
    vectors = []
    geo = design(ex)
    for rid in ids:
        filename = rid + ".pt"
        assert sha(root / filename) == info[filename]
        item = attach(load_case(root, rid), ex, geo.get(rid))
        assert torch.equal(item["params"], item["ar"]["design"])
        vectors.append(item["params"].clone())
    z = fit(vectors)
    assert len(z["mask"]) == len(vector_names(ex))
    transformed = torch.stack([feature(x, z) for x in vectors])
    assert torch.all(transformed[:, ~torch.tensor(z["mask"])] == 0)
    assert torch.amax(torch.abs(transformed.double().mean(0))) < 1e-6
    previous = V / "out/review24/scales" / f"{ex}.json"
    if previous.exists():
        profile = rd(previous)
        assert all(profile[k] == z[k] for k in z)
        assert profile["train_digest"] == sha(index)
    return dict(
        ex=ex,
        n=len(ids),
        columns=list(vector_names(ex)),
        train_digest=sha(index),
        files=sha(root / "ready.json"),
        train_ids=ids,
        **z,
        peak=float(transformed.abs().amax()),
        control_profile=sha(previous) if previous.exists() else None,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    D.mkdir(exist_ok=True)
    assert not (D / "verified.json").exists()
    hashes = {}
    for ex in EXAMPLES:
        p = D / (ex + ".json")
        row = calibrate(ex)
        if p.exists():
            assert rd(p) == row
        else:
            dump(p, row)
        hashes[ex] = sha(p)
        print(
            ex,
            row["n"],
            len(row["mask"]),
            sum(row["mask"]),
            round(row["peak"], 4),
            bool(row["control_profile"]),
            flush=True,
        )
    dump(
        D / "verified.json",
        dict(profiles=hashes, source=sha(__file__), code=commit(), at=now()),
    )
