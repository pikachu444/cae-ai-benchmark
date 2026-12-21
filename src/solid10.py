"""Static FE adaptation. One known load per design. All architectures use the same C3D10 sampling.
No stresses, plasticity, auxiliary time samples, rigid tools or invented solver responses.
"""

import math, random
import torch
from crashtral.armadillo.config import load
from crashtral_adapter import mesh_record
from crashtral.armadillo.fields import Norm
from crashtral.armadillo.objective import losses
from crashtral_adapter import Armadillo
from crashtral.armadillo.optim import make_optim, update
from crashbench.data.schema import Sample
from nemo8.reference import standard, relative, loss
from dynamic10 import move


def solid_config(name, parameters):
    cfg = load(name)
    cfg.update(
        static_solid=True,
        design_vector=True,
        conditioning=list(parameters),
        moving_part=-1,
        rigid_material=-1,
    )
    cfg["loss"].update(von_mises=0.0, plastic_strain=0.0)
    return cfg


class Displacements(Norm):
    def normalize(self, targets, time, transform=None):
        mean, scale = self.at(time, transform)
        return {"displacement": (targets["displacement"] - mean) / scale}


def lift(values, indices):
    """C3D10 storage order. Endpoints repeat for actual corners. No target data in the lift."""
    return 0.5 * (values[indices[:, 0]] + values[indices[:, 1]])


def adj(edges, n):
    ids = torch.arange(n, device=edges.device)
    return torch.cat([edges.T, edges.T.flip(0), ids.repeat(2, 1)], 1).contiguous()


class Static:
    def __init__(self, root, spec, device):
        self.root, self.device = root, device
        self.name = spec["model"]
        self.ex = spec["ex"]
        if (
            self.ex not in ("E8", "E9", "09")
            or spec["role"] != "main"
            or (spec["updates"], spec["batch"], spec["seed"]) != (8000, 1, 41)
        ):
            raise ValueError("unauthorized trial")
        self.meta = d = torch.load(
            root / (self.ex + ".pt"), weights_only=True, map_location="cpu"
        )
        if not d["train"] or not d["val"] or set(d["train"]) & set(d["val"]):
            raise ValueError("split")
        self.pool = list(d["train"])
        self.order = random.Random(41)
        self.aug = random.Random(141)
        self.samples = self.supervised = 0
        self.total = 8000
        self.schedules = []
        torch.manual_seed(41)
        rate = spec["rate"]
        self.stats = move(d["stats"], device)
        self.lite = self.name.startswith("lite-")
        if self.lite:
            self.cfg = cfg = solid_config(self.name, d["params"])
            cfg["muon_lr"] *= rate / cfg["optimizer"]["adamw_lr"]
            cfg["optimizer"]["adamw_lr"] = rate
            self.model = Armadillo(cfg).to(device)
            self.opts = make_optim(self.model, cfg)
            self.norm = Displacements(config=cfg, **move(d["norm"], device))
        else:
            from nemo8.models import CrashReference, optimizers

            self.model = CrashReference(
                self.name, 1, design_channels=4 + len(d["params"]), bounds=d["bounds"]
            ).to(device)
            self.opts = optimizers(self.model, rate)
            self.schedules = [
                torch.optim.lr_scheduler.CosineAnnealingLR(o, self.total, eta_min=3e-7)
                for o in self.opts
            ]

    def evaluate(self, rid, train):
        raw = torch.load(
            self.root / (rid + ".pt"), mmap=True, weights_only=True, map_location="cpu"
        )
        xyz = raw["mesh"]["coords"].to(self.device)
        design = standard(
            raw["parameters"].float().to(self.device), self.stats["params"]
        )
        u = raw["u"].to(self.device)
        ids = raw["lift"].to(self.device)
        if self.lite:
            mesh = mesh_record(move(raw["mesh"], self.device))
            sample = Sample(
                mesh,
                design,
                xyz.new_zeros(()),
                {"displacement": u[raw["corners"].to(self.device)]},
            )
            route = move(raw["route"], self.device)
            result = self.model(sample, self.norm, route)
            mean, scale = self.norm.at(sample.time)
            field = lift(result["displacement"], ids)
            if train:
                objective, terms = losses(sample, result, self.norm, route)
                # Supervise displacement on the entire C3D10 field with a shared corner lift.
                full = loss(field, (u - mean) / scale)
                return objective + self.cfg["loss"]["displacement"] * (
                    full - terms["displacement"]
                )
            return field * scale + mean, u
        material = raw["material"].to(self.device)
        features = torch.cat([material, design.expand(len(xyz), -1)], 1)
        x = standard(xyz, self.stats["position"])
        kw = {}
        if self.name == "meshgraphnet":
            conn = adj(raw["route"]["edge_pairs"].to(self.device), len(xyz))
            kw.update(
                edge_index=conn,
                edge_attr=standard(relative(x, conn), self.stats["edge"]),
            )
        if self.name == "geotransolver":
            kw.update(frame=1)
        result = self.model(x, design=features, **kw).reshape_as(x)
        field = lift(result - x, ids)
        if train:
            return loss(field, standard(u, self.stats["u"]))
        return field * (self.stats["u"][1] + 1e-8) + self.stats["u"][0], u

    def update(self, step):
        self.model.train()
        index = (step - 1) % len(self.pool)
        if index == 0:
            self.order.shuffle(self.pool)
        for optimizer in self.opts:
            optimizer.zero_grad(set_to_none=True)
        objective = self.evaluate(self.pool[index], True)
        if not torch.isfinite(objective):
            raise ArithmeticError("nonfinite objective")
        objective.backward()
        if self.lite:
            update(self.model, self.opts, step, self.total)
        else:
            for optimizer in self.opts:
                optimizer.step()
            for scheduler in self.schedules:
                scheduler.step()
        self.samples += 1
        self.supervised += 1
        return float(objective.detach())

    @torch.inference_mode()
    def validation(self, check):
        self.model.eval()
        results = []
        for rid in self.meta["val"]:
            check()
            pred, u = self.evaluate(rid, False)
            sse = float((pred.double() - u.double()).square().sum())
            ref = float(u.double().square().sum())
            if not math.isfinite(sse) or ref <= 0:
                raise ArithmeticError("invalid validation")
            results.append(
                dict(
                    id=rid,
                    components=u.numel(),
                    sse_mm2=sse,
                    rmse_mm=math.sqrt(sse / u.numel()),
                    rel_pct=100 * math.sqrt(sse / ref),
                )
            )
        return results
