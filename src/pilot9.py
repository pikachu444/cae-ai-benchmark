"""Validation-only budget. The only training entry point is a fixed 800-update pilot."""

import torch
import random, math, statistics, time
from crashbench.data.schema import Mesh, Sample
from nemo8.reference import standard, physical, relative, loss
from ar9 import network, pair
from crashtral.armadillo.config import load
from crashtral.armadillo.fields import augment, Norm
from crashtral_adapter import Armadillo
from crashtral.armadillo.optim import make_optim
from crashtral.armadillo.trial import step_batch


def move(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(move(v, device) for v in x)
    return x


def frame(a, j):
    return Sample(
        a["mesh"], a["params"], a["time"][j], {k: v[j] for k, v in a["targets"].items()}
    )


def load_case(root, rid):
    a = torch.load(
        root / (rid + ".pt"), weights_only=True, map_location="cpu", mmap=True
    )
    a["mesh"] = Mesh(**a["mesh"])
    return a


def absolute_future(u, initial, j=None):
    """Build [N,T,3] or [N,3] only after broadcasting the rest geometry along time."""
    if u.ndim != 3 or initial.shape != u.shape[1:] or u.size(-1) != 3:
        raise ValueError("trajectory shape")
    if j is not None:
        if not 1 <= j < len(u):
            raise ValueError("future frame required")
        return u[j] + initial
    return (u[1:] + initial[None]).transpose(0, 1)


class Trial:
    def __init__(self, root, spec, device):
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
        frames = (
            range(1, self.horizon + 1)
            if self.lite or self.tc
            else range(self.horizon // 4)
            if self.ar
            else [None]
        )
        self.pool = [(rid, j) for rid in d["train"] for j in frames]
        self.order = random.Random(41)
        self.aug = random.Random(141)
        torch.manual_seed(41)
        self.stats = move(d["stats"], device)
        self.cal = move(d["calibration"], device)
        self.schedules = []
        if self.lite:
            self.cfg = cfg = load(self.name)
            cfg["muon_lr"] *= self.lr / cfg["optimizer"]["adamw_lr"]
            cfg["optimizer"]["adamw_lr"] = self.lr
            self.norm = Norm(**d["norm"], config=cfg).to(device)
            self.model = Armadillo(cfg).to(device)
            self.opts = make_optim(self.model, cfg)
        else:
            if self.ar:
                self.model = network().to(device)
                self.opts = [
                    torch.optim.Adam(
                        self.model.parameters(),
                        lr=self.lr,
                        fused=str(device).startswith("cuda"),
                    )
                ]
            else:
                from nemo8.models import CrashReference, optimizers

                kw = {}
                if self.name == "figconvunet":
                    if spec["role"] == "control":
                        if self.ex != "E03":
                            raise ValueError("original range restricted")
                    else:
                        kw.update(bounds=d["bounds"])
                    kw["upstream_axis"] = False
                self.model = CrashReference(self.name, self.horizon, **kw).to(device)
                self.opts = optimizers(self.model, self.lr)
            self.schedules = [
                torch.optim.lr_scheduler.CosineAnnealingLR(o, 800, eta_min=3e-7)
                for o in self.opts
            ]

    def inputs(self, a):
        x = standard(a["mesh"].coords.to(self.device), self.stats["position"])
        if self.tc:
            return dict(x=x)
        edge = a["adj"].to(self.device)
        return dict(
            x=x,
            thickness=standard(a["thickness"].to(self.device), self.stats["thickness"]),
            edge_index=edge,
            edge_attr=standard(relative(x, edge), self.stats["edge"]),
        )

    def update(self, step):
        self.model.train()
        idx = (step - 1) % len(self.pool)
        if idx == 0:
            self.order.shuffle(self.pool)
        rid, j = self.pool[idx]
        a = load_case(self.root, rid)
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
                800,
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
            objective = loss(estimate, truth)
        objective.backward()
        for opt in self.opts:
            opt.step()
        for scheduler in self.schedules:
            scheduler.step()
        return float(objective.detach())

    @torch.inference_mode()
    def prediction(self, a, check):
        self.model.eval()
        if self.lite:
            route = move(a["route"], self.device)
            seq = []
            for j in range(1, self.horizon + 1):
                if j % 10 == 0:
                    check()
                q = frame(a, j).to(self.device)
                pred = self.model(q, self.norm, route)
                seq.append(self.norm.physical(pred, q.time)["displacement"])
            return torch.stack(seq)
        if self.ar:
            # Initial velocity and prescribed DOFs only. No teacher at any validation step.
            g = move(a["ar"], self.device)
            state = dict(g, previous=g["before"], current=g["reference"])
            seq = []
            for j in range(self.horizon // 4):
                check()
                nxt, _ = self.model.advance(state, self.cal)
                u = nxt - g["reference"]
                moving = g["moving"]
                u[moving, 2] = u[moving, 2].mean()
                nxt = g["reference"] + u
                state.update(previous=state["current"], current=nxt)
                seq.append(u * g["scale"])
            return torch.stack(seq)
        inputs = self.inputs(a)
        if self.tc:
            fields = []
            for j in range(1, self.horizon + 1):
                if j % 10 == 0:
                    check()
                fields.append(self.model(**inputs, frame=j))
            pos = torch.stack(fields)
        else:
            pos = self.model(**inputs).transpose(0, 1)
        return physical(pos, self.stats["position"]) - a["mesh"].coords.to(self.device)

    def validation(self, check):
        results = []
        for rid in self.meta["val"]:
            check()
            a = load_case(self.root, rid)
            pred = self.prediction(a, check).cpu()
            mask = a["ar"]["body"]
            truth = (
                a["targets"]["displacement"][4::4]
                if self.ar
                else a["targets"]["displacement"][1:]
            )
            assert pred.shape == truth.shape
            target = truth[:, mask].double()
            diff = pred[:, mask].double() - target
            rel = float(diff.norm() / target.norm()) * 100
            if not math.isfinite(rel) or rel <= 0:
                raise ArithmeticError("invalid validation")
            results.append(
                dict(
                    id=rid,
                    rel_pct=rel,
                    rmse_mm=float(diff.square().mean().sqrt()),
                    frames=len(target),
                )
            )
        return results


def pilot(root, spec, device, progress, checkpoint):
    start = time.monotonic()
    trial = Trial(root, spec, device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    losses = []
    begin = time.monotonic()
    for step in range(1, 801):
        progress(step - 1)
        value = trial.update(step)
        if not math.isfinite(value):
            raise ArithmeticError("nonfinite loss")
        losses.append(value)
        if step % 200 == 0:
            checkpoint(trial, step, losses)
    progress(800)
    end = time.monotonic()
    results = trial.validation(lambda: progress(800))
    return dict(
        spec=spec,
        updates=800,
        samples=800,
        supervised_times=800 * trial.labels,
        history=[statistics.mean(losses[i : i + 100]) for i in range(0, 800, 100)],
        seconds=end - begin,
        setup_s=begin - start,
        validation_s=time.monotonic() - end,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_available()
        else None,
        validation=results,
        relative_pct=statistics.mean(r["rel_pct"] for r in results),
        rmse_mm=statistics.mean(r["rmse_mm"] for r in results),
        stopped="pilot_budget",
        convergence="not_inferred_from_LR_pilot",
    )
