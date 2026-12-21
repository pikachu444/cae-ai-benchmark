"""Hash actual direct-model input tensors and measure any design collisions in validation."""
from collections import Counter
from context import now, rd, dump, table, sha, commit
from inputs import digest, mask_of
from replay import load_case, DATA, EX, OUT
from nemo8.reference import standard
import torch


def inspect(ex, ready):
    path = DATA / (ex + ".pt")
    assert sha(path) == ready[path.name]
    meta = torch.load(path, map_location="cpu", weights_only=True)
    stats = meta["stats"]
    detail = []
    for split in ("train", "val"):
        for rid in meta[split]:
            assert sha(DATA / (rid + ".pt")) == ready[rid + ".pt"]
            a = load_case(DATA, rid)
            mesh = a["mesh"]
            mask = mask_of(mesh, ex)
            x = standard(mesh.coords, stats["position"])
            feat = torch.cat((x, standard(a["thickness"], stats["thickness"])), dim=1)
            # With fixed weights and horizon, edge attributes are deterministic
            # functions of positions and the ordered list of edges.
            body = mesh.shells[mesh.material_id != 3]
            assert int(body.min()) >= 0
            local_ids = mask.long().cumsum(0) - 1
            detail.append(dict(
                id=rid, split=split, body_xyz=digest(mesh.coords[mask]),
                connectivity=digest(local_ids[body]), geometry=digest(x),
                direct=digest(feat), adjacency=digest(a["adj"]),
            ))
    path = OUT / (ex + "_features.csv")
    table(path, detail)
    counts = {}
    for label, fields in [
        ("GeoTransolver", ("geometry",)),
        ("Transolver_FIG", ("direct",)),
        ("MGN", ("direct", "adjacency")),
        ("deformable_connectivity", ("connectivity",)),
        ("deformable_xyz", ("body_xyz",)),
    ]:
        def key(item):
            return tuple(item[k] for k in fields)
        train = {key(r) for r in detail if r["split"] == "train"}
        vals = Counter(key(r) for r in detail if r["split"] == "val")
        counts[label] = dict(train=len(train), val=len(vals),
                             max_identical=max(vals.values()),
                             val_with_identical_train=sum(n for k, n in vals.items() if k in train),
                             overall=len(train.union(vals)))
    print(ex, counts, flush=True)
    dump(OUT / (ex + "_features.json"), dict(
        features=counts, details=sha(path), at=now(), code=sha(__file__),
        commit=commit(), data=sha(DATA / "ready.json"), metadata=ready[ex + ".pt"],
    ))


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    ready = rd(DATA / "ready.json")
    for label in EX:
        inspect(label, ready)
