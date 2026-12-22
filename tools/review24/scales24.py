"""Training-only descriptors for single-factor tests and observed input ranges."""

import hashlib
import numpy as np
import torch
from scipy.spatial import cKDTree
from context import V, record, dump, table, sha, now
from local16 import data
from dynamic10 import load_case
from shared16 import attach, vector_names
from nemo8.reference import standard

OUT = V / "out/review24/scales"


def bounds(values):
    assert torch.isfinite(values).all()
    return [float(values.min()), float(values.max())]


def profile(ex):
    root = data(ex)
    split = torch.load(root / (ex + ".pt"), map_location="cpu", weights_only=True)
    stats = split["stats"]["position"]
    geometry = {}
    distances = []
    counts = []
    features = []
    details = []
    for rid in split["train"]:
        case = attach(load_case(root, rid), ex, None)
        coords = standard(case["mesh"].coords, stats)
        local = case["route"]["shared"]
        g = case["params"]
        features.append(g)
        assert (local.shape, g.shape) == ((len(coords), 27), (27,))
        details.append(
            dict(
                id=rid,
                n=len(coords),
                xyz=bounds(coords),
                local=bounds(local),
                global_input=bounds(g),
            )
        )
        digest = hashlib.sha256(coords.contiguous().numpy().tobytes()).hexdigest()
        if digest not in geometry:
            tree = cKDTree(coords.numpy())
            d, _ = tree.query(coords.numpy(), k=[2, 8, 32])
            occupancy = np.stack(
                [
                    tree.query_ball_point(coords.numpy(), r, return_length=True)
                    for r in (0.05, 0.25)
                ],
                axis=-1,
            )
            geometry[digest] = (d, occupancy)
        d, c = geometry[digest]
        distances.append(d)
        counts.append(c)
    d = np.concatenate(distances)
    c = np.concatenate(counts)
    g = torch.stack(features).double()
    mu = g.mean(0)
    # Population spread as in R datapipes/datapipe.py:619–653. Avoid cancellation at constants.
    sigma = (g.var(dim=0, correction=0) + 1e-8).sqrt()
    varying = (g.max(0).values - g.min(0).values) > 1e-5
    z = torch.where(varying, (g - mu) / (sigma + 1e-8), 0.0)
    new = np.median(d[:, 1:], axis=0)
    assert 0 < new[0] <= new[1]
    names = vector_names(ex)

    def total(k):
        return [min(a[k][0] for a in details), max(a[k][1] for a in details)]

    result = dict(
        ex=ex,
        n=len(features),
        train_digest=sha(root / (ex + ".pt")),
        geometry_count=len(geometry),
        position_std_mm=stats[1].tolist(),
        horizon=split["horizon"],
        xyz=total("xyz"),
        local=total("local"),
        design=bounds(g),
        varying=[name for name, flag in zip(names, varying) if flag],
        globals={name: bounds(g[:, i]) for i, name in enumerate(names)},
        z=bounds(z),
        center=mu.tolist(),
        scale=sigma.tolist(),
        mask=varying.tolist(),
        radii=new.tolist(),
        self_only=(c == 1).mean(0).tolist(),
        median_counts=np.median(c, axis=0).tolist(),
        median_nn=float(np.median(d[:, 0])),
        at_cap=(c >= np.array([8, 32])).mean(0).tolist(),
        at=now(),
    )
    dump(OUT / (ex + ".json"), result)
    table(OUT / (ex + ".csv"), details)
    print(
        ex,
        result["xyz"],
        result["design"],
        result["local"],
        result["self_only"],
        result["radii"],
        result["varying"],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    record(
        OUT,
        dict(
            examples=["E03", "E10", "E08"],
            split="train",
            radii=[0.05, 0.25],
            knn=[8, 32],
        ),
    )
    for e in ["E03", "E10", "E08"]:
        profile(e)
