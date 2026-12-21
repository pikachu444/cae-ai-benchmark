"""Read only phase-one train and validation. Derive clamps from exact source assembly IDs."""

from model_deps import root as model_root
from context import V, rd, sha, record, dump, now
from ar9 import pair
from crashbench.sims.examples import EXAMPLES
from context import rows
import json, sys
from crashbench.data import CrashDataset
from crashtral.armadillo.fields import Norm, regular_frames
from crashtral.armadillo.config import load
from crashtral.armadillo.adapter import prepare, deformable_route
from nemo8.reference import mesh_edges, nodal, relative, standard, preset
from nemo8.autoregressive import operators, targets
import torch, time, io, zipfile
from collections import defaultdict

ROOT = V / "out/review10"
RAW = ROOT / "raw"
DATA = ROOT / "dynamic"
CONFIG = load()


def geometry(mesh, params, fixed_ids):
    xyz = mesh.coords
    body = torch.zeros(len(xyz), dtype=torch.bool)
    body[mesh.shells[mesh.material_id != 3].flatten()] = True
    moving = (mesh.node_part == 2) & ~body
    fixed = ~(moving | body)
    fixed[fixed_ids] = True
    free = (~fixed)[:, None].expand(-1, 3).clone()
    free[moving, :2] = False
    kind = torch.zeros_like(mesh.node_part, dtype=torch.long)
    kind[fixed] = 1
    kind[moving] = 2
    structural = mesh_edges(mesh.shells, len(xyz), False, mesh.pairs)
    scale = (
        relative(xyz, structural)[:, -1].median() / preset("meshgraphnet_ar")["radius"]
    )
    if not (scale > 0 and moving.any() and body.any()):
        raise ValueError("invalid reference or impactor")
    reference = xyz / scale
    before = reference.clone()
    before[moving, 2] += 2 * params[0] * 10 / scale
    return dict(
        reference=reference,
        structural=structural,
        normal=~fixed,
        free=free,
        type=kind,
        before=before,
        scale=scale,
        body=body,
        moving=moving,
        prescribed=reference,
    )


def clamped(ex, rid, mesh, params):
    example = EXAMPLES[ex]
    allow = set(example.param_space.ranges) | {"material", "run_id"}
    if ex == "E06":
        allow.add("assembly_gap")
    source = example.build({k: v for k, v in params.items() if k in allow})
    assert torch.equal(torch.tensor(source.quads)[:, 1:] - 1, mesh.shells), rid
    assert (torch.tensor(source.nodes) - mesh.coords).abs().max() < 0.0011, rid
    return torch.tensor(source.fixed, dtype=torch.long) - 1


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
    manifest = {r["run_id"]: r for r in rows(RAW / "index.csv")}
    params = {key: json.loads(r["params"]) for key, r in manifest.items()}
    meta = dict(
        train=[],
        val=[],
        horizon=max(round(params[r.run_id]["end_time"] * 2) for r in train.runs),
        lengths={},
    )
    norm = Norm.fit(train, CONFIG)
    if ex == "E02":
        # Raw solver end != last usable sample. Never infer pad labels from the requested deck time.
        meta["horizon"] = len(norm.s) - 1
        meta["cutoffs_ms"] = {}
    print(now(), ex, "time statistics", flush=True)
    sums = Sums()
    rest = []
    for split in ("train", "val"):
        ds = train if split == "train" else read_data(ex, split)
        for i, run in enumerate(ds.runs):
            rid = run.run_id
            meta[split].append(rid)
            frames = [0] + torch.where(regular_frames(ds.times(i), CONFIG))[0].tolist()
            length = len(frames) - 1
            meta["lengths"][rid] = length
            row = manifest[rid]
            if ex == "E02" and row["tags"] == "wall_ke_stop":
                cut = float(row["t_ke_1pct"])
                delta = cut - float(ds.times(i)[frames[-1]])
                assert (
                    0.0 <= float(row["wall_ke_fraction"]) <= 0.01 and 0 <= delta <= 0.51
                ), (rid, delta)
                meta["cutoffs_ms"][rid] = cut
            else:
                assert length == round(params[rid]["end_time"] * 2), (rid, length)
            assert 4 <= length <= meta["horizon"], (rid, length)
            q = ds.sample(i, frames)
            assert torch.allclose(q.time, torch.arange(length + 1) * 0.5, atol=0.01)
            m = q.mesh
            g = geometry(m, q.params, clamped(ex, rid, m, params[rid]))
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
                for j in range(length // 4):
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
        policy=sha(V / "conf/decision_v10.json"),
    )
    if not (DATA / "run.json").exists():
        record(DATA, cfg)
    else:
        assert rd(DATA / "run.json")["config"] == cfg
    todo = ["E01", "E04", "E05", "E06", "E08", "E09", "E02"]
    if (DATA / "E01.json").exists() and not (DATA / "E02.json").exists():
        record(
            ROOT / "packing_E02" / __import__("context").commit()[:10],
            dict(
                **cfg,
                observations="0.5 ms grid truncated at registered KE stop, actual labels only",
                prior=sha(DATA / "run.json"),
            ),
        )
    for ex in todo:
        if (DATA / (ex + ".json")).exists():
            continue
        try:
            preprocess(ex)
        except Exception:
            import traceback

            traceback.print_exc()
    assert all((DATA / (ex + ".json")).exists() for ex in todo)
    files = {p.name: sha(p) for p in sorted(DATA.glob("*.pt"))}
    assert len(files) == 775
    dump(DATA / "ready.json", files)
