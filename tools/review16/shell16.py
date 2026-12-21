"""v16 shell adapter. Original update objectives, equal design channels, no measured-clock features."""

import torch
import random
from nemo8.reference import standard, physical, relative, loss
from ar9 import pair
from armadillo.config import load
from armadillo.fields import augment, Norm
from armadillo.optim import make_optim
from armadillo.trial import step_batch


from dynamic10 import move, frame, load_case, absolute_future, Dynamic
from shared16 import SharedCrash, Direct, Recurrent, attach, vector_names, LOCAL


class Shell16(Dynamic):
    def __init__(self, root, spec, device, geometry):
        self.geometry = geometry
        self.root, self.device = root, device
        self.name, self.ex, self.lr = spec["model"], spec["ex"], spec["rate"]
        self.lite = self.name.startswith("lite-")
        self.ar = self.name == "meshgraphnet_ar"
        self.tc = self.name == "geotransolver"
        self.meta = d = torch.load(
            root / (self.ex + ".pt"), map_location="cpu", weights_only=True
        )
        self.horizon = d["horizon"]
        if not d["train"] or not d["val"] or set(d["train"]) & set(d["val"]):
            raise ValueError("split")
        self.labels = self.horizon if not (self.lite or self.tc or self.ar) else 1
        if (
            (spec["role"], spec["updates"]) not in (("pilot", 800), ("main", 8000))
            or spec["batch"] != 1
            or spec["seed"] != 41
        ):
            raise ValueError("only authorized single-seed mains")
        self.total = spec["updates"]
        names = vector_names(self.ex)
        if spec["track"] == "p2_collision":
            assert d["fields"] == ["displacement"] and self.horizon == 120
        if self.total == 800:
            assert self.ex in ("E03", "E07", "E10") and not self.lite
        self.lengths = d.get(
            "lengths", {rid: self.horizon for rid in d["train"] + d["val"]}
        )
        self.pool = []
        for rid in d["train"]:
            stop = self.lengths[rid]
            if not 0 < stop <= self.horizon:
                raise ValueError("time outside model support")
            frames = (
                range(1, stop + 1)
                if self.lite or self.tc
                else range(stop // 4)
                if self.ar
                else [None]
            )
            self.pool.extend((rid, j) for j in frames)
        self.samples = self.supervised = 0
        self.order = random.Random(41)
        self.aug = random.Random(141)
        torch.manual_seed(41)
        self.stats = move(d["stats"], device)
        self.cal = move(d["calibration"], device)
        self.schedules = []
        if self.lite:
            self.cfg = cfg = load(self.name)
            cfg.update(design_vector=True, conditioning=list(names))
            if spec["track"] == "p2_collision":
                cfg["displacement_only"] = True
                cfg["loss"].update(von_mises=0.0, plastic_strain=0.0)
            cfg["muon_lr"] *= self.lr / cfg["optimizer"]["adamw_lr"]
            cfg["optimizer"]["adamw_lr"] = self.lr
            self.norm = Norm(**d["norm"], config=cfg).to(device)
            self.model = SharedCrash(cfg).to(device)
            self.opts = make_optim(self.model, cfg)
        else:
            if self.ar:
                self.model = Recurrent(len(names)).to(device)
                self.opts = [
                    torch.optim.Adam(
                        self.model.parameters(),
                        lr=self.lr,
                        fused=str(device).startswith("cuda"),
                    )
                ]
            else:
                from nemo8.models import optimizers

                bounds = d["bounds"] if self.name == "figconvunet" else None
                self.model = Direct(
                    self.name, self.horizon, len(names), LOCAL, bounds
                ).to(device)
                self.opts = optimizers(self.model, self.lr)
            self.schedules = [
                torch.optim.lr_scheduler.CosineAnnealingLR(o, self.total, eta_min=3e-7)
                for o in self.opts
            ]

    def case(self, rid):
        item = load_case(self.root, rid)
        # Nominal requested times only. The measured solver clock never conditions any model.
        clock = item["time"]
        nominal = torch.arange(len(clock)) * 0.5
        assert (clock - nominal).abs().max() < 0.01
        item["time"] = nominal
        return attach(item, self.ex, self.geometry.get(rid))

    def inputs(self, a):
        x = standard(a["mesh"].coords.to(self.device), self.stats["position"])
        result = dict(
            x=x,
            local=a["route"]["shared"].to(self.device),
            design=a["params"].to(self.device),
        )
        if self.name == "meshgraphnet":
            edge = a["adj"].to(self.device)
            result.update(
                edge_index=edge,
                edge_attr=standard(relative(x, edge), self.stats["edge"]),
            )
        return result

    def update(self, step):
        self.model.train()
        idx = (step - 1) % len(self.pool)
        if idx == 0:
            self.order.shuffle(self.pool)
        rid, j = self.pool[idx]
        a = self.case(rid)
        self.samples += 1
        self.supervised += 1 if j is not None else self.lengths[rid]
        if self.lite:
            aug, rot = augment(frame(a, j), self.aug, self.ex, self.cfg)
            return step_batch(
                self.model,
                self.opts,
                [
                    (
                        aug.to(self.device),
                        move(a["route"], self.device),
                        rot.to(self.device),
                    )
                ],
                self.norm,
                self.cfg["loss"],
                step,
                self.total,
            )["loss"]
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        u = a["targets"]["displacement"]
        if self.ar:
            r = pair(a["ar"], u, j)
            objective = self.model.training_objective(move(r, self.device), self.cal)
        else:
            inputs = self.inputs(a)
            target = absolute_future(u, a["mesh"].coords, j)
            truth = standard(target.to(self.device), self.stats["position"])
            estimate = self.model(**inputs, frame=j)
            if not self.tc:
                # E02 has case-specific termination times. No loss on unobserved frames.
                estimate = estimate[:, : self.lengths[rid]]
            if estimate.shape != truth.shape:
                raise ValueError("target shape")
            objective = loss(estimate, truth)
        objective.backward()
        for opt in self.opts:
            opt.step()
        for scheduler in self.schedules:
            scheduler.step()
        return float(objective.detach())

    @torch.inference_mode()
    def field(self, rid, check):
        a = self.case(rid)
        truth = a.pop("targets")["displacement"][4::4]
        a["targets"] = {}
        mask = a["ar"]["body"]
        if self.tc or self.lite:
            # Direct time queries have no previous-frame state.
            pred = []
            for j in range(4, len(a["time"]), 4):
                check()
                if self.tc:
                    value = self.model(**self.inputs(a), frame=j)
                    value = physical(value, self.stats["position"]) - a[
                        "mesh"
                    ].coords.to(self.device)
                else:
                    q = frame(a, j).to(self.device)
                    result = self.model(q, self.norm, move(a["route"], self.device))
                    value = self.norm.physical(result, q.time)["displacement"]
                pred.append(value)
            pred = torch.stack(pred)
        else:
            pred = self.prediction(a, check)
            if not self.ar:
                pred = pred[3::4]
        return pred.cpu(), truth, mask
