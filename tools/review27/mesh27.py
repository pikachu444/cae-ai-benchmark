"""Training meshes only. The extra graph snapshots diagnose scale, never tune with validation or test geometry."""

from statistics import median

import numpy as np
import torch
from local16 import data
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from context import V, commit, dump, now, rd, sha, table
from nemo8.autoregressive import contact_edges
from nemo8.reference import standard

ROOT = V / "out/review27/mesh"
EX = (
    "E07",
    "E10",
    "E08",
    "09",
    "01",
    "02",
    "E8",
    "E9",
    "E01",
    "E02",
    "E03",
    "E04",
    "E05",
    "E06",
    "E09",
)


def graph(coords, edges):
    n = len(coords)
    a, b = edges
    idx = a != b
    a, b = a[idx], b[idx]
    g = csr_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    g = g.maximum(g.T)
    components, lab = connected_components(g, directed=False)
    starts = np.linspace(0, n - 1, 8, dtype=np.int64)
    dist = dijkstra(g, indices=starts, limit=15, unweighted=True)
    reached = np.isfinite(dist)
    counts = np.bincount(lab)
    length = np.linalg.norm(coords[a] - coords[b], axis=1)
    return dict(
        edges=g.nnz // 2,
        isolated=np.mean(g.getnnz(axis=1) == 0) * 100,
        components=int(components),
        edge_mm=np.median(length),
        hop15_all=reached.mean() * 100,
        hop15_component=(reached.sum(1) / counts[lab[starts]]).mean() * 100,
        hop15_mm=np.median(
            [
                np.linalg.norm(coords[r] - coords[i], axis=1).max()
                for i, r in zip(starts, reached)
            ]
        ),
    )


def grids(x, bounds):
    low = np.array(bounds["aabb_min"])
    high = np.array(bounds["aabb_max"])
    assert (high > low).all()
    z = (x - low) / (high - low)
    occupied = []
    for dims in ((2, 64, 64), (64, 2, 64), (64, 64, 2)):
        # Nearest grid knot is an occupancy proxy, not FIG's actual kNN selection.
        knots = np.rint(np.clip(z, 0, 1) * (np.array(dims) - 1)).astype(int)
        occupied.append(np.unique(np.ravel_multi_index(knots.T, dims)).size)
    return dict(
        fig_out=np.mean(((z < 0) | (z > 1)).any(1)) * 100,
        fig_old_out=np.mean((np.abs(x) > 2).any(1)) * 100,
        occupied=np.mean(occupied) / 8192 * 100,
        points_per_occupied=len(x) / np.mean(occupied),
        points_per_grid=len(x) / 8192,
    )


def measure(ex, rid, meta, root):
    d = torch.load(
        root / (rid + ".pt"), map_location="cpu", mmap=True, weights_only=True
    )
    xyz = d["mesh"]["coords"]
    n = len(xyz)
    x = standard(xyz, meta["stats"]["position"]).numpy()
    m = d["mesh"]
    route = d["route"]
    dyn = "ar" in d
    edges = d["adj"].numpy() if dyn else route["edge_pairs"].numpy().T
    raw = xyz.numpy()
    topo = graph(raw, edges)
    grid = grids(x, meta["bounds"])
    tree = cKDTree(x)
    distances = tree.query(x, k=[2, 8, 16, 32])[0]
    assert n >= 32 and np.isfinite(distances).all()
    self_only = (distances[:, 0] > 0.05).mean() * 100
    small = tree.query_ball_point(x, 0.05, return_length=True)
    big = tree.query_ball_point(x, 0.25, return_length=True)
    part = m["part_id"]
    present = route["present"].bool()
    active = route["weights"] > 0
    patches = route["patch_centers"].numpy()
    occupancy = np.bincount(route["element_patch"].numpy(), minlength=len(patches))
    assert occupancy.max() <= 128 and active.shape[1] == 4
    q = dict(
        id=rid,
        n=n,
        elements=len(part),
        surf=len(active),
        parts=int(torch.unique(part).numel()),
        slice_load=n / 128,
        geo_self=self_only,
        n_small=np.median(small),
        n_big=np.median(big),
        sat32=(big >= 32).mean() * 100,
        d16=np.median(distances[:, 2]),
        patches=len(patches),
        patch_load=np.mean(occupancy),
        capacity_max=occupancy.max(),
        liif_self=float((active.sum(1) == 1).float().mean() * 100),
        connectors=len(m["pairs"]),
        connector_fraction=float(present.any(1).float().mean() * 100),
        neighbor_count=float(active.sum(1).float().mean()),
        patch_mm=float(route["patch_radius"].median()),
        **topo,
        **grid,
    )
    if dyn:
        a = d["ar"]
        mask = a["body"]
        scale = float(a["scale"])
        disp = d["targets"]["displacement"]
        last = (len(disp) - 1) // 4 * 4
        assert last >= 4
        worlds = [
            a["reference"],
            a["reference"] + disp[last // 8 * 4] / scale,
            a["reference"] + disp[last] / scale,
        ]
        captured = []
        for w in worlds:
            extra = contact_edges(w, a["structural"], 0.05)
            cross = mask[extra[0]] != mask[extra[1]]
            participants = torch.unique(extra[0])
            captured.append(
                (
                    extra.shape[1] // 2,
                    int(cross.sum()) // 2,
                    len(participants) / n * 100,
                )
            )
        q.update(
            ar_mm=0.05 * scale,
            ar_extra0=captured[0][0],
            ar_extra_max=max(r[0] for r in captured),
            ar_cross=max(r[1] for r in captured),
            ar_participation=max(r[2] for r in captured),
        )
    return {
        k: v.item() if isinstance(v, np.generic) else v for k, v in q.items()
    }, distances[:, [1, 3]]


def audit(ex):
    path = ROOT / ex
    path.mkdir(exist_ok=False)
    root = data(ex)
    tag = sha(root / (ex + ".pt"))
    meta = torch.load(root / (ex + ".pt"), weights_only=True, map_location="cpu")
    assert set(meta["train"]).isdisjoint(meta["val"]) and len(
        set(meta["train"])
    ) == len(meta["train"])
    digest = rd(root / "ready.json")
    assert digest[ex + ".pt"] == tag
    rows = []
    d = []
    for rid in meta["train"]:
        assert sha(root / (rid + ".pt")) == digest[rid + ".pt"]
        r, a = measure(ex, rid, meta, root)
        rows.append(r)
        d.append(a)
    table(path / "geometry.csv", rows)
    radii = np.median(np.concatenate(d, axis=0), axis=0)
    stats = {k: float(median(r[k] for r in rows)) for k in rows[0] if k != "id"}
    maxima = {k: max(r[k] for r in rows) for k in stats}
    if ex in ("E03", "E08", "E10"):
        assert np.allclose(
            radii, rd(V / "out/review24/scales" / (ex + ".json"))["radii"], atol=1e-7
        )
    dump(
        path / "verified.json",
        dict(
            ex=ex,
            n_train=len(rows),
            train_digest=tag,
            sha=sha(path / "geometry.csv"),
            at=now(),
            source=sha(__file__),
            commit=commit(),
            median=stats,
            maximum=maxima,
            radii=radii.tolist(),
        ),
    )
    print(
        now(),
        ex,
        len(rows),
        stats["n"],
        stats["geo_self"],
        stats["hop15_all"],
        radii,
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    for ex in EX:
        if not (ROOT / ex / "verified.json").exists():
            audit(ex)
