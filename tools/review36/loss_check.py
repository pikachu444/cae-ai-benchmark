"""Does the rigid impactor in the loss hurt the PhysicsNeMo direct models?

Trains one model twice on the same FE designs, order and initial weights:
  all   loss and position scale from every node (review16 objective)
  body  loss and position scale from the deformable nodes only (the scored part)
and prints the validation score of the deformable nodes. --scaled adds the output scale of
docs/PROTOCOL37.md, x + s f instead of x + f.

    python loss_check.py E02 transolver body --fe <folder of <run_id>.npz> --out fits

Each npz holds t [T], u [T,N,3], xyz, shells, part, thickness, fixed, rigid and params (JSON).
crashbench must be importable.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for folder in ("tools/review16", "src"):
    sys.path.insert(0, str(ROOT / folder))

from crashbench.data.schema import PARAM_SCALES, Mesh
from shared16 import LOCAL, Direct, attach, vector_names

from armadillo.adapter import prepare
from armadillo.config import load
from armadillo.fields import body as body_nodes
from armadillo.fields import regular_frames
from grid9 import train_bounds
from nemo8.models import optimizers
from nemo8.reference import mesh_edges, moments, nodal, physical, relative, standard

RATE = {"meshgraphnet": 8e-4, "transolver": 1e-4, "geotransolver": 5e-5, "figconvunet": 6.4e-3}
IMPACTOR = 2


def design_vector(raw):
    raw = dict(raw)
    raw.setdefault("wall_friction", raw.get("friction", 0))
    raw.setdefault("barrier_distance", raw.get("barrier_gap", raw.get("gap", 0.25)))
    return torch.tensor([float(raw.get(k, 0)) / s for k, s in PARAM_SCALES.items()])


def record(path, row, cfg):
    """The per-design record of pack10 and shared16, built from one solved design."""
    z = np.load(path)
    xyz, thickness = torch.tensor(z["xyz"]), torch.tensor(z["thickness"])
    shells, part = torch.tensor(z["shells"]).long(), torch.tensor(z["part"]).long()
    material = torch.ones(len(shells), dtype=torch.long)
    material[torch.isin(part, torch.tensor(z["rigid"]).long())] = 3
    node_part = torch.zeros(len(xyz), dtype=torch.long)
    node_part[shells] = part[:, None]
    none = torch.zeros((0, 2), dtype=torch.long)
    mesh = Mesh(xyz, shells, part, thickness, node_part, material, none, none, path.stem)

    deformable = body_nodes(mesh, cfg)
    moving = (node_part == IMPACTOR) & ~deformable
    fixed = ~(moving | deformable)
    fixed[torch.tensor(z["fixed"]).long()] = True
    free = (~fixed)[:, None].expand(-1, 3).clone()
    free[moving, :2] = False
    kind = torch.zeros_like(node_part)
    kind[fixed], kind[moving] = 1, 2

    time_ms = torch.tensor(z["t"])
    keep = torch.where(regular_frames(time_ms, cfg))[0].tolist()
    if "wall_ke_stop" in row["tags"]:
        keep = [i for i in keep if float(time_ms[i]) <= float(row["t_ke_1pct"]) + 1e-4]
    u = torch.tensor(z["u"][[0] + keep])
    a = dict(
        mesh=mesh,
        params=design_vector(json.loads(str(z["params"]))),
        thickness=nodal(shells, thickness, len(xyz)),
        route=prepare(mesh, cfg),
        ar=dict(type=kind, free=free, body=deformable),
    )
    a = attach(a, path.stem[:3], None)
    return dict(
        id=path.stem,
        xyz=xyz,
        u=u - u[:1],
        body=deformable,
        edges=mesh_edges(shells, len(xyz)),
        local=a["route"]["shared"],
        design=a["params"],
    )


def dataset(ex, folder, nodes):
    cfg = load()
    with open(ROOT / "conf/index.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["run_id"].startswith(ex)]
    train, val = (
        [record(folder / f"{r['run_id']}.npz", r, cfg) for r in rows if r["split"] == split]
        for split in ("train", "val")
    )
    x = torch.stack([a["design"] for a in train]).double()
    varies = x.amax(0) - x.amin(0) > 1e-5
    spread = (x.var(0, correction=0) + 1e-8).sqrt() + 1e-8
    for a in train + val:
        a["z"] = torch.where(varies, (a["design"].double() - x.mean(0)) / spread, 0.0).float()

    def used(a):
        return a["body"] if nodes == "body" else slice(None)

    position = moments([(a["u"] + a["xyz"])[:, used(a)] for a in train], "train")
    edge = moments([relative(standard(a["xyz"], position), a["edges"]) for a in train], "train")
    return train, val, position, edge


def output_scale(train, spread):
    """RMS of the deformable training displacement in units of the position spread."""
    total = sum(float((a["u"][1:, a["body"]] / spread).double().square().sum()) for a in train)
    count = sum((len(a["u"]) - 1) * int(a["body"].sum()) * 3 for a in train)
    return (total / count) ** 0.5


class Trainer:
    def __init__(self, ex, name, nodes, folder, seed, updates, scaled=False):
        self.name, self.nodes = name, nodes
        self.train, self.val, self.position, self.edge = dataset(ex, folder, nodes)
        self.single_time = name == "geotransolver"
        self.scale = output_scale(self.train, self.position[1]) if scaled else 1.0
        bounds = None
        if name == "figconvunet":
            bounds = train_bounds([standard(a["xyz"], self.position) for a in self.train], "train")
        horizon = max(len(a["u"]) - 1 for a in self.train)
        torch.manual_seed(seed)
        self.model = Direct(name, horizon, len(vector_names(ex)), LOCAL, bounds)
        for module in self.model.modules():
            if hasattr(module, "activation_checkpointing"):
                module.activation_checkpointing = False
        self.opts = optimizers(self.model, RATE[name])
        self.schedules = [
            torch.optim.lr_scheduler.CosineAnnealingLR(o, updates, eta_min=3e-7) for o in self.opts
        ]
        self.order = random.Random(seed)
        self.pool = [
            (i, j)
            for i, a in enumerate(self.train)
            for j in (range(1, len(a["u"])) if self.single_time else [None])
        ]

    def predict(self, a, j=None):
        x, extra = standard(a["xyz"], self.position), {}
        if self.name == "meshgraphnet":
            extra = dict(
                edge_index=a["edges"], edge_attr=standard(relative(x, a["edges"]), self.edge)
            )
        if self.single_time:
            extra["frame"] = j
        y = self.model(x=x, local=a["local"], design=a["z"], **extra)
        if self.scale == 1.0:
            return y
        x = x if y.ndim == 2 else x[:, None]
        return x + self.scale * (y - x)

    def update(self, step):
        if step % len(self.pool) == 0:
            self.order.shuffle(self.pool)
        i, j = self.pool[step % len(self.pool)]
        a = self.train[i]
        if self.single_time:
            truth, estimate = a["u"][j] + a["xyz"], self.predict(a, j)
        else:
            truth = (a["u"][1:] + a["xyz"]).transpose(0, 1)
            estimate = self.predict(a)[:, : truth.shape[1]]
        error = (estimate.float() - standard(truth, self.position)).square()
        value = (error[a["body"]] if self.nodes == "body" else error).mean()
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        value.backward()
        for opt in self.opts:
            opt.step()
        for schedule in self.schedules:
            schedule.step()
        return float(value.detach())

    @torch.inference_mode()
    def score(self):
        """Relative L2 (%) and RMSE (mm) of the deformable nodes every 2 ms, per validation design."""
        self.model.eval()
        rows = {}
        for a in self.val:
            frames = range(4, len(a["u"]), 4)
            if self.single_time:
                field = torch.stack([physical(self.predict(a, j), self.position) for j in frames])
            else:
                field = physical(self.predict(a), self.position).transpose(0, 1)
                field = field[[j - 1 for j in frames]]
            truth = a["u"][list(frames)][:, a["body"]].double()
            square = ((field - a["xyz"])[:, a["body"]] - truth).square()
            rows[a["id"]] = dict(
                relative_l2=100 * float((square.sum() / truth.square().sum()).sqrt()),
                rmse_mm=float(square.mean().sqrt()),
            )
        self.model.train()
        return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("example")
    p.add_argument("model", choices=RATE)
    p.add_argument("nodes", choices=("all", "body"))
    p.add_argument("--fe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--updates", type=int, default=800)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--scaled", action="store_true")
    o = p.parse_args()
    torch.set_num_threads(o.threads)
    trainer = Trainer(o.example, o.model, o.nodes, o.fe, o.seed, o.updates, o.scaled)
    start = time.time()
    for step in range(o.updates):
        value = trainer.update(step)
        if (step + 1) % 100 == 0:
            print(f"{step + 1} loss {value:.5f} {time.time() - start:.0f} s", flush=True)
    rows = trainer.score()
    mean = sum(r["relative_l2"] for r in rows.values()) / len(rows)
    nodes = o.nodes + ("-scaled" if o.scaled else "")
    print(f"{o.example} {o.model} {nodes} seed {o.seed}: {mean:.3f} % (scale {trainer.scale:.5f})")
    o.out.mkdir(parents=True, exist_ok=True)
    name = f"{o.example}_{o.model}_{nodes}_{o.seed}_{o.updates}.json"
    (o.out / name).write_text(json.dumps(dict(loss=value, designs=rows), indent=1))


if __name__ == "__main__":
    main()
