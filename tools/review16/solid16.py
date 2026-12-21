"""v16 static parity. Original common C3D10 corner lift and objectives."""

import torch, random
from solid10 import (
    Static,
    adj,
    lift,
    solid_config,
    Displacements,
    Armadillo,
    make_optim,
    move,
    standard,
    MixedMesh,
    Sample,
    losses,
    loss,
    relative,
)
from shared16 import Direct


class Solid16(Static):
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
            from nemo8.models import optimizers

            self.model = Direct(
                self.name, 1, len(d["params"]), 4, bounds=d["bounds"]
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
            mesh = MixedMesh(**move(raw["mesh"], self.device))
            sample = Sample(
                mesh,
                design,
                xyz.new_zeros(()),
                {"displacement": u[raw["corners"].to(self.device)]} if train else {},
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
        result = self.model(x, local=material, design=design, **kw).reshape_as(x)
        field = lift(result - x, ids)
        if train:
            return loss(field, standard(u, self.stats["u"]))
        return field * (self.stats["u"][1] + 1e-8) + self.stats["u"][0], u

    @torch.inference_mode()
    def field(self, rid, check):
        pred, truth = self.evaluate(rid, False)
        return (
            pred.cpu()[None],
            truth.cpu()[None],
            torch.ones(len(truth), dtype=torch.bool),
        )
