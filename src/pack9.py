"""Freeze exactly the private train and validation records used by 63 paired LR pilots."""

from model_deps import root as model_root
from context import V, rd, sha, record, dump, now
from ar9 import geometry, pair
from crashbench.data import CrashDataset
from crashtral.armadillo.fields import Norm, regular_frames
from crashtral.armadillo.config import load
from crashtral.armadillo.adapter import prepare, deformable_route
from nemo8.reference import mesh_edges, nodal, relative, standard
from nemo8.autoregressive import operators, targets
import torch, time, io, zipfile
from collections import defaultdict

ROOT = V / "out/review9"
RAW = ROOT / "raw"
DATA = ROOT / "prepared"
CONFIG = load()


class Sums:
    """Equal designs for R; pooled node/edge counts for Pfaff."""

    def __init__(self):
        self.parts = defaultdict(list)

    def add(self, name, x, pooled=False):
        x = x.double().reshape(-1, x.shape[-1])
        if not len(x):
            return
        if not x.isfinite().all():
            raise ValueError(name)
        self.parts[name].append(
            (len(x) if pooled else 1, x.mean(0), x.square().mean(0))
        )

    def get(self, name):
        rows = self.parts[name]
        n = sum(r[0] for r in rows)
        if not n:
            raise ValueError(name)
        mu = sum(c * m for c, m, s in rows) / n
        sq = sum(c * s for c, m, s in rows) / n
        return mu.float(), ((sq - mu.square()).clamp_min(0) + 1.0e-8).sqrt().float()


def save(p, d):
    with p.open("xb") as dest:
        torch.save(d, dest)


def read_data(ex, split):
    assert split in ("train", "val")
    return CrashDataset(RAW / "index.csv", split, [ex], data_root=RAW)


def preprocess(ex):
    train = read_data(ex, "train")
    meta = dict(train=[], val=[], horizon=dict(E03=20, E07=28, E10=72)[ex])
    norm = Norm.fit(train, CONFIG)
    print(now(), ex, "time statistics", flush=True)
    sums = Sums()
    rest = []
    for split in ("train", "val"):
        ds = train if split == "train" else read_data(ex, split)
        for i, run in enumerate(ds.runs):
            rid = run.run_id
            meta[split].append(rid)
            frames = [0] + torch.where(regular_frames(ds.times(i), CONFIG))[0].tolist()
            q = ds.sample(i, frames)
            assert torch.allclose(
                q.time, torch.arange(meta["horizon"] + 1) * 0.5, atol=0.01
            )
            m = q.mesh
            g = geometry(m, q.params, ex)
            disp = q.targets["displacement"]
            assert disp[0].abs().max() < 0.0001
            assert (
                disp[:, ~g["normal"]].abs().max() < 0.001
                if (~g["normal"]).any()
                else True
            )
            adj = mesh_edges(m.shells, len(m.coords), welds=m.pairs)
            t = nodal(m.shells, m.thickness, len(m.coords))
            if split == "train":
                sums.add("position", disp + m.coords)
                sums.add("thickness", t)
                rest.append((m.coords, adj))
                for j in range(meta["horizon"] // 4):
                    r = pair(g, disp, j)
                    _, mesh, world = operators(
                        g["reference"], r["current"], g["structural"], 0.05
                    )
                    sums.add("mesh", mesh, True)
                    sums.add("world", world, True)
                    sums.add("velocity", r["current"] - r["previous"], True)
                    sums.add(
                        "output",
                        targets(r["previous"], r["current"], r["future"])[g["normal"]],
                        True,
                    )
            p = DATA / (rid + ".pt")
            if not p.exists():
                route = deformable_route(m, prepare(m, CONFIG), CONFIG)
                tmp = p.with_suffix(".tmp")
                torch.save(
                    dict(
                        mesh=vars(m),
                        params=q.params,
                        time=q.time,
                        targets=q.targets,
                        ar=g,
                        adj=adj,
                        thickness=t,
                        route=route,
                    ),
                    tmp,
                )
                tmp.replace(p)
            if i % 10 == 0:
                print(now(), rid, split, i, len(ds), flush=True)
    pos = sums.get("position")
    coords = []
    for xyz, adj in rest:
        coords.append(standard(xyz, pos))
        sums.add("edge", relative(coords[-1], adj))
    from grid9 import train_bounds

    bounds = train_bounds(coords, "train")
    xyz = torch.cat(coords)
    original = 100 * float((xyz.abs() > 2).any(1).double().mean())
    assert not set(meta["train"]) & set(meta["val"])
    save(
        DATA / (ex + ".pt"),
        dict(
            **meta,
            norm={k: getattr(norm, k) for k in ("mu", "s", "eps", "vm")},
            stats={k: sums.get(k) for k in ("position", "thickness", "edge")},
            calibration={
                k: sums.get(k) for k in ("velocity", "mesh", "world", "output")
            },
            bounds=bounds,
        ),
    )
    dump(
        DATA / (ex + ".json"),
        dict(**meta, bounds=bounds, original_outside_pct=original),
    )
    print(now(), ex, bounds, original, flush=True)


if __name__ == "__main__":
    cfg = dict(
        settings=sha(model_root("crashtral") / "armadillo.json"),
        nemo=sha(V / "conf/nemo8.json"),
        split=sha(RAW / "index.csv"),
        policy=sha(V / "conf/decision_v9.json"),
    )
    if not (DATA / "run.json").exists():
        record(DATA, cfg)
    else:
        assert rd(DATA / "run.json")["config"] == cfg
    for ex in ["E03", "E07", "E10"]:
        if not (DATA / (ex + ".json")).exists():
            preprocess(ex)
    files = {p.name: sha(p) for p in sorted(DATA.glob("*.pt"))}
    assert len(files) == 302
    dump(DATA / "ready.json", files)
