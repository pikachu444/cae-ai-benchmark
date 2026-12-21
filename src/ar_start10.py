"""Validation only. Quantify the initial impulse, actual message paths and the scale of second differences."""

from context import V, rd, dump, record, table, sha, commit
from dynamic10 import load_case
from nemo8.autoregressive import contact_edges, preset
from scipy.spatial import cKDTree
import torch, statistics
import numpy as np


def initial(a):
    g = a["ar"]
    u = a["targets"]["displacement"][::4, g["body"]].double()
    assert abs(u[0]).max() < 0.0001
    acc = u[1:] - 2 * u[:-1] + torch.cat((u[:1], u[:-2]))
    pos = g["reference"]
    recipe = preset("meshgraphnet_ar")
    src, dst = torch.cat(
        (contact_edges(pos, g["structural"], recipe["radius"]), g["structural"]), dim=1
    )
    connected = g["moving"].clone()
    direct = int((connected[src] & g["body"][dst]).sum())
    for _ in range(recipe["depth"]):
        connected[dst[connected[src]]] = True
    near = cKDTree(pos[g["moving"]].numpy()).query(pos[g["body"]].numpy())[0]
    assert u[1].norm() > 0
    return dict(
        first_mm=float(u[1].square().mean().sqrt()),
        zero_accel_pct=float(100 * acc.norm() / u[1:].norm()),
        first_energy_pct=float(100 * acc[0].square().sum() / acc.square().sum()),
        before_mm=float(min(near) * g["scale"]),
        radius_mm=float(recipe["radius"] * g["scale"]),
        direct=direct,
        coverage_pct=float(100 * connected[g["body"]].float().mean()),
        first_reachable_pct=float(
            100 * u[1, connected[g["body"]]].square().sum() / u[1].square().sum()
        ),
    )


def frame_table(folder):
    results = rd(folder / "summary.json")
    records = [rd(f) for f in sorted(folder.glob("E*.json"))]
    assert len(records) == results["cases"] and all(r["dt_ms"] == 2 for r in records)
    out = []
    for batch in zip(*(r["frames"] for r in records), strict=True):
        assert len({t["ms"] for t in batch}) == 1
        summary = {
            k + "_" + m: statistics.mean(r[k][m] for r in batch)
            for k in ("teacher", "rollout")
            for m in ("rmse_mm", "rel_pct")
        }
        out.append(dict(ms=batch[0]["ms"], **summary))
    return out


if __name__ == "__main__":
    root = V / "out/review9/prepared"
    dest = V / "out/review10/ar_start" / commit()[:10]
    record(
        dest,
        dict(
            split="val",
            source=sha(root / "ready.json"),
            config=sha(V / "conf/nemo8.json"),
            updates=0,
        ),
    )
    items = []
    groups = {}
    for ex in ("E03", "E07", "E10"):
        group = []
        for rid in rd(root / (ex + ".json"))["val"]:
            row = initial(load_case(root, rid))
            group.append(row)
            items.append(dict(id=rid, **row))
        means = {key: statistics.mean(x[key] for x in group) for key in group[0]}
        groups[ex] = dict(
            count=len(group), disconnected=sum(r["direct"] == 0 for r in group), **means
        )
        print(ex, groups[ex], flush=True)
    table(dest / "checks.csv", items)
    dump(dest / "summary.json", groups)
