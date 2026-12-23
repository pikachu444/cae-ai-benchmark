"""Study-1 shell trainer with two corrections on top of review16.

1. PhysicsNeMo direct models: loss and position scale use the deformable nodes only, as the
   score and the Crashtral objective do. NVIDIA's crash preprocessing removes the rigid wall
   from the mesh (PhysicsNeMo-Curator, WallNodeFilter). Our impactor moves, so that filter
   does not catch it and it used to take 8-55 % of the loss nodes. It stays in the input.
2. Predictions at every 0.5 ms output step.
"""

import torch
from dynamic10 import absolute_future, frame, load_case, move
from grid9 import train_bounds
from nemo8.models import optimizers
from nemo8.reference import loss, moments, physical, relative, standard
from shared16 import LOCAL, Direct, vector_names
from shell16 import Shell16


def body_statistics(root, train):
    """Per-axis position and edge moments of the deformable nodes, training designs only."""
    cases = [load_case(root, rid) for rid in train]
    position = moments(
        [(a["targets"]["displacement"] + a["mesh"].coords)[:, a["ar"]["body"]] for a in cases], "train"
    )
    edge = moments([relative(standard(a["mesh"].coords, position), a["adj"]) for a in cases], "train")
    return dict(position=position, edge=edge)


class Shell36(Shell16):
    def __init__(self, root, spec, device, geometry):
        super().__init__(root, spec, device, geometry)
        self.masked = not (self.lite or self.ar)
        if self.masked:
            self.stats = dict(self.stats, **move(body_statistics(root, self.meta["train"]), device))
            if self.name == "figconvunet":
                self.refit_grid()

    def refit_grid(self):
        """The FIGConvUNet box is expressed in scaled coordinates, so it follows the new scale."""
        position = move(self.stats["position"], "cpu")
        coords = [standard(load_case(self.root, rid)["mesh"].coords, position) for rid in self.meta["train"]]
        torch.manual_seed(41)
        design = len(vector_names(self.ex))
        self.model = Direct(self.name, self.horizon, design, LOCAL, train_bounds(coords, "train"))
        self.model = self.model.to(self.device)
        self.opts = optimizers(self.model, self.lr)
        self.schedules = [
            torch.optim.lr_scheduler.CosineAnnealingLR(o, self.total, eta_min=3e-7) for o in self.opts
        ]

    def update(self, step):
        if not self.masked:
            return super().update(step)
        self.model.train()
        index = (step - 1) % len(self.pool)
        if index == 0:
            self.order.shuffle(self.pool)
        rid, j = self.pool[index]
        a = self.case(rid)
        self.samples += 1
        self.supervised += 1 if j is not None else self.lengths[rid]
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        target = absolute_future(a["targets"]["displacement"], a["mesh"].coords, j)
        truth = standard(target.to(self.device), self.stats["position"])
        estimate = self.model(**self.inputs(a), frame=j)
        if not self.tc:
            estimate = estimate[:, : self.lengths[rid]]
        body = a["ar"]["body"].to(self.device)
        objective = loss(estimate[body], truth[body])
        objective.backward()
        for opt in self.opts:
            opt.step()
        for scheduler in self.schedules:
            scheduler.step()
        return float(objective.detach())

    @torch.inference_mode()
    def field_fine(self, rid, check):
        """Prediction and truth [T,N,3] in mm at 0.5, 1.0, ... ms, and the deformable-node mask."""
        if self.ar:
            raise ValueError("MeshGraphNet-AR advances 2 ms per step")
        self.model.eval()
        a = self.case(rid)
        truth = a.pop("targets")["displacement"][1:]
        a["targets"] = {}
        if not (self.lite or self.tc):
            return self.prediction(a, check).cpu(), truth, a["ar"]["body"]
        rows = []
        for j in range(1, len(a["time"])):
            check()
            if self.tc:
                value = physical(self.model(**self.inputs(a), frame=j), self.stats["position"])
                value = value - a["mesh"].coords.to(self.device)
            else:
                q = frame(a, j).to(self.device)
                value = self.norm.physical(self.model(q, self.norm, move(a["route"], self.device)), q.time)[
                    "displacement"
                ]
            rows.append(value.cpu())
        return torch.stack(rows), truth, a["ar"]["body"]
