"""Adapters for the frozen entry.py shell runs. No worker or queue imports."""

import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("STRESS42_CODE", HERE / "code"))  # training code of the 24,000-update runs
sys.dont_write_bytecode = True
sys.path[:0] = [str(CODE), str(CODE / "package/src")]

import torch
from torch import nn
from armadillo.config import load
from armadillo.fields import Norm, valid_shells
from dynamic10 import absolute_future, move
from nemo8.reference import loss, physical, standard

MODELS = ("meshgraphnet", "transolver", "figconvunet", "geotransolver", "meshgraphnet_ar")
LITE = ("lite-5M", "lite-29M")
FIELDS = ("von_mises", "plastic_strain")
DEFAULTS = tuple(load()["loss"][k] for k in FIELDS)
CASES = HERE / "cases"


def study(ex):
    """Track of a shell example: study 1 E01–E10, study 2 01 and 02."""
    if re.fullmatch(r"E(?:0[1-9]|10)", ex):
        return "p1_dynamic"
    if ex in ("01", "02"):
        return "p2_collision"
    raise ValueError("shell example E01–E10, 01 or 02 required")


def metadata(root, ex):
    name = ex + r"_\d+" if study(ex) == "p1_dynamic" else "G" + ex + r"[a-f0-9]{7}"
    meta = torch.load(root / (ex + ".pt"), map_location="cpu", weights_only=True)
    if any(len(meta["norm"].get(k, ())) != 2 for k in ("vm", "eps")):
        raise ValueError("displacement-only data, add the fields with pack_stress42.py")
    train, val = meta["train"], meta["val"]
    if not train or not val or set(train) & set(val):
        raise ValueError("invalid train/val split")
    if any(not re.fullmatch(name, rid) for rid in train + val):
        raise ValueError("unexpected design identifier")
    return meta


def checked_case(t, rid, split):
    if split not in ("train", "val") or rid not in t.meta[split]:
        raise ValueError("design outside authorized split")
    a = t.case(rid)
    length = t.lengths[rid]
    shape = (length + 1, len(a["mesh"].shells))
    if any(k not in a["targets"] for k in FIELDS):
        raise ValueError("displacement-only data has no shell targets")
    if (len(a["time"]) != length + 1 or len(a["targets"]["displacement"]) != length + 1
            or any(a["targets"][k].shape != shape for k in FIELDS)):
        raise ValueError("case length or element count mismatch")
    return a


def normalize(values, norm):
    vm, eps = values.unbind(-1)
    return torch.stack(((vm - norm.vm[0]) / norm.vm[1],
                        (torch.asinh(eps / norm.config["eps_scale"]) - norm.eps[0])
                        / norm.eps[1]), -1)


def invert(values, norm):
    vm, eps = values.unbind(-1)
    return torch.stack((vm * norm.vm[1] + norm.vm[0],
                        norm.config["eps_scale"] * torch.sinh(eps * norm.eps[1] + norm.eps[0])), -1)


def fit_fields(t, eps_scale=None):
    """Largest values and, for another eps_scale, new plastic-strain statistics. Training designs only."""
    scale = t.norm.config["eps_scale"] if eps_scale is None else eps_scale
    if not scale > 0:
        raise ValueError("positive eps_scale required")
    top, count, total, square = torch.zeros(2), 0, 0.0, 0.0
    for rid in t.meta["train"]:
        a = checked_case(t, rid, "train")
        for tick in range(1, t.lengths[rid] + 1):
            valid, truth = observed(a, tick, t.norm)
            if not len(truth):
                continue
            top = torch.maximum(top, truth.max(0).values.cpu())
            z = torch.asinh(truth[:, 1].double() / scale)
            count, total, square = count + len(z), total + float(z.sum()), square + float(z.square().sum())
    t.bound = top.to(t.norm.vm.device)
    if scale != t.norm.config["eps_scale"]:
        mean = total / count
        std = max(square / count - mean**2, 1e-16) ** 0.5
        t.norm.eps = torch.tensor([mean, std], device=t.norm.eps.device, dtype=t.norm.eps.dtype)
        t.norm.config = dict(t.norm.config, eps_scale=scale)
    return dict(eps_scale=scale, eps=t.norm.eps.tolist(), top=top.tolist())


def observed(a, tick, norm):
    y = a["targets"]
    active = y.get("active")
    valid = valid_shells(a["mesh"], None if active is None else active[tick], norm.config)
    truth = torch.stack([y[k][tick, valid] for k in FIELDS], -1)
    return valid, truth.to(norm.vm.device)


def elements(nodes, mesh, valid):
    corners = mesh.shells[valid]
    if corners.shape[1] != 4 or (corners < 0).any():
        raise ValueError("four shell nodes required")
    return nodes[corners.to(nodes.device)].float().mean(1)


def combined(base, nodes, a, ticks, norm, weights, scale):
    """nodes [N,observed frames,2]. Pool by active shell-frame, including short E02."""
    if weights == (0., 0.):
        return base
    if nodes.shape != (len(a["mesh"].coords), len(ticks), 2):
        raise ValueError("nodal field shape")
    sums = nodes.new_zeros(2)
    count = 0
    for i, tick in enumerate(ticks):
        valid, truth = observed(a, tick, norm)
        pred = elements(nodes[:, i], a["mesh"], valid)
        diff = pred - normalize(truth, norm)
        sums = sums + diff.square().sum(0)
        count += len(truth)
    if not count:
        return base
    vm, eps = sums / count
    return base + scale**2 * (weights[0] * vm + weights[1] * eps)


class WideLinear(nn.Linear):
    """Keep the original GEMM shape even when the CPU selects kernels by output width."""
    def forward(self, x):
        n = self.xyz
        bias = self.bias
        xyz = nn.functional.linear(x, self.weight[:n], None if bias is None else bias[:n])
        fields = nn.functional.linear(x, self.weight[n:], None if bias is None else bias[n:])
        return torch.cat((xyz, fields), -1)


def widen(t, mode, path=None):
    # Only the node head is eligible. Never silently pick among equal-width heads.
    frames = 1 if t.tc or t.ar else t.horizon
    size = frames * 3
    net = t.model if t.ar else t.model.net if t.tc else t.model.net.net
    root = net.output if t.ar else net
    if path is None and t.name == "transolver":  # attention layers can have the same width
        path = f"blocks.{len(root.blocks) - 1}.ln_mlp2.1"
    candidates = [(key, m) for key, m in root.named_modules()
                  if isinstance(m, nn.Linear) and m.out_features == size]
    if path is not None:
        candidates = [(key, m) for key, m in candidates if key == path]
    if len(candidates) != 1:
        raise ValueError(f"specify --head relative to output/backbone, matches: {[k for k,_ in candidates]}")
    key, old = candidates[0]
    device = old.weight.device
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.random.default_generator.manual_seed(41)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(41)
        new = WideLinear(old.in_features, frames * 5, bias=old.bias is not None,
                         device=old.weight.device, dtype=old.weight.dtype)
        new.xyz = size
        for before, after in zip(old.parameters(), new.parameters(), strict=True):
            after[:size].copy_(before)
            if mode == "continue":
                after[size:].zero_()
    root.set_submodule(key, new)
    # Shell16 already built fresh optimizers with the original parameter groups.
    replacements = dict(zip(old.parameters(), new.parameters(), strict=True))
    for opt in t.opts:
        if opt.state:
            raise ValueError("a fresh optimizer is required")
        for group in opt.param_groups:
            group["params"] = [replacements.get(p, p) for p in group["params"]]
    return net, frames


def predict(t, fn, *args, **kwargs):
    """Split before unit36/37 and rest addition, or before AR loss/advance."""
    if not t.readout:
        return fn(*args, **kwargs), None
    backbone, frames = t.readout
    extra = []

    def split(module, inputs, result):
        fig = t.name == "figconvunet"
        raw = result[0] if fig else result
        if raw.shape[-1] != 5 * frames:
            raise ValueError(f"{t.name} expected {5 * frames} output columns, got {raw.shape}")
        xyz, fields = raw.split((3 * frames, 2 * frames), -1)
        extra.append(fields.reshape(-1, frames, 2))
        return (xyz.contiguous(), *result[1:]) if fig else xyz.contiguous()

    with backbone.register_forward_hook(split, prepend=True):
        result = fn(*args, **kwargs)
    (fields,) = extra
    return result, fields


def read_checkpoint(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def build(app, spec, root=CASES, device="cpu"):
    """entry.child initialization including the signed design, output and AR profiles."""
    from method29 import bind
    from shell16 import Shell16
    from adapt19 import TimedShell

    ex, name = spec["ex"], spec["model"]
    if spec["track"] != study(ex) or name not in MODELS + LITE:
        raise ValueError("shell model required")
    meta = app["examples"][ex]
    data = metadata(root, ex)
    if any(data[k] != meta[k] for k in ("train", "val")):
        raise ValueError("application split differs from data")
    if name not in LITE:
        import lazy20
        if not getattr(lazy20, "ready42", False):  # it may run only once per process
            lazy20.setup()
            lazy20.ready42 = True
    cls = TimedShell if name == "meshgraphnet_ar" else Shell16
    # For study 2 the frozen trainer switches Crashtral's stress outputs off. Its study 1 setting keeps them.
    t = cls(root, dict(spec, track="p1_dynamic") if name in LITE else spec, device, meta["geometry"])
    bind(t, spec, app, meta)
    t.scale = 1.
    if spec["id"].startswith("eq38-"):
        from unit38 import apply
        apply(t, spec, app, meta)
        if not t.ar:
            t.scale = app["output_units38"][ex]["scale"]
    if t.tc:
        from unit36 import set_unit
        p = app["target36"][ex]
        if (not spec["id"].startswith("rms36-") or p["train_ids"] != meta["train"]
                or p["data"] != meta["files"][ex + ".pt"]):
            raise ValueError("wrong Geo output profile")
        t.scale = p["scale"]
        set_unit(t.model.net, t.scale)
    t.readout = None
    if not t.lite:
        t.norm = Norm(**data["norm"], config=load()).to(device)
    return t


def setup_run(t, mode, updates, rate, head):
    if mode not in ("joint", "continue") or updates < 1:
        raise ValueError("expected a run with positive updates")
    t.total = updates
    if t.lite:  # predicts all three fields already; its own schedule follows t.total
        if mode != "joint" or rate not in (None, t.lr) or head is not None:
            raise ValueError("Crashtral trains jointly from the start at its own learning rate")
        return
    t.readout = widen(t, mode, head)
    for opt, schedule in zip(t.opts, t.schedules, strict=True):
        schedule.T_max = updates
        if rate is not None:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] = rate
            schedule.base_lrs = [rate] * len(opt.param_groups)
            schedule._last_lr = schedule.base_lrs.copy()


def objective(t, a, j, weights):
    from adapt19 import conditioned
    from ar9 import pair

    u = a["targets"]["displacement"]
    if t.ar:
        state = conditioned(pair(a["ar"], u, j), j, t.horizon)
        base, fields = predict(t, t.model.training_objective, move(state, t.device), t.cal)
        ticks = [4 * (j + 1)]
    else:
        future = absolute_future(u, a["mesh"].coords, j)
        target = standard(future.to(t.device), t.stats["position"])
        pred, fields = predict(t, t.model, **t.inputs(a), frame=j)
        if t.tc:
            ticks = [j]
        else:
            ticks = range(1, len(u))
            pred = pred[:, :len(ticks)]
            fields = fields[:, :len(ticks)]
        base = loss(pred, target)
    return combined(base, fields, a, ticks, t.norm, weights, t.scale)


def update(t, step, weights):
    if t.lite:
        t.cfg["loss"].update(zip(FIELDS, weights))
        return float(t.update(step))
    t.model.train()
    idx = (step - 1) % len(t.pool)
    if idx == 0:
        t.order.shuffle(t.pool)
    rid, j = t.pool[idx]
    a = checked_case(t, rid, "train")
    for opt in t.opts:
        opt.zero_grad(set_to_none=True)
    value = objective(t, a, j, weights)
    if not torch.isfinite(value):
        raise FloatingPointError(f"nonfinite objective at step {step}")
    value.backward()
    for opt in t.opts:
        opt.step()
    for schedule in t.schedules:
        schedule.step()
    t.samples += 1
    t.supervised += 1 if j is not None else t.lengths[rid]
    return float(value.detach())


def application(path):
    contents = path.read_bytes()
    return json.loads(contents), hashlib.sha256(contents).hexdigest()


def compatible(cp, spec):
    if cp["spec"] != spec or ("run" not in cp and cp["updates"] != 24000):
        raise ValueError("expected matching final 24,000-update checkpoint or stress run")


def save_run(path, t, run, step, before):
    state = dict(spec=run["spec"], run=run, updates=step, before=before,
                 state=t.model.state_dict(), optimizers=[o.state_dict() for o in t.opts],
                 schedules=[s.state_dict() for s in t.schedules], samples=t.samples,
                 supervised=t.supervised, pool=t.pool, order=t.order.getstate(),
                 augmentation=t.aug.getstate(), cpu=torch.get_rng_state(),
                 python=random.getstate())
    if torch.device(t.device).type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(t.device)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore(t, cp, run):
    if cp["run"] != run or cp["updates"] != cp["samples"] or not 0 <= cp["updates"] <= t.total:
        raise ValueError("resume settings or progress mismatch")
    t.model.load_state_dict(cp["state"], strict=True)
    for opt, state in zip(t.opts, cp["optimizers"], strict=True):
        opt.load_state_dict(state)
    for schedule, state in zip(t.schedules, cp["schedules"], strict=True):
        schedule.load_state_dict(state)
    t.samples, t.supervised, t.pool = cp["samples"], cp["supervised"], cp["pool"]
    t.order.setstate(cp["order"])
    t.aug.setstate(cp["augmentation"])
    random.setstate(cp["python"])
    torch.set_rng_state(cp["cpu"])
    if torch.device(t.device).type == "cuda":
        torch.cuda.set_rng_state(cp["cuda"], t.device)
    return cp["updates"], cp["before"]


def predictions(t, a):
    """Yield physical displacement and normalized fields at 2 ms, 4 ms, ..."""
    from adapt19 import conditioned
    from crashbench.data.schema import Sample

    ticks = range(4, len(a["time"]), 4)
    if t.lite:
        route = move(a["route"], t.device)
        for tick in ticks:
            q = Sample(a["mesh"], a["params"], a["time"][tick], {}).to(t.device)
            raw = t.model(q, t.norm, route)
            u = t.norm.physical(raw, q.time)["displacement"]
            yield tick, u, torch.stack([raw[k] for k in FIELDS], -1)
    elif t.ar:
        g = move(a["ar"], t.device)
        state = dict(g, previous=g["before"], current=g["reference"])
        moving = g["moving"]
        for j, tick in enumerate(ticks):
            r = conditioned(state, j, t.horizon)
            (nxt, _), extra = predict(t, t.model.advance, r, t.cal)
            disp = nxt - g["reference"]
            disp[moving, 2] = disp[moving, 2].mean()
            state.update(previous=state["current"], current=g["reference"] + disp)
            yield tick, disp * g["scale"], None if extra is None else extra[:, 0]
    else:
        inputs = t.inputs(a)
        coords = a["mesh"].coords.to(t.device)
        if not t.tc:
            positions, extra = predict(t, t.model, **inputs)
        for tick in ticks:
            if t.tc:
                pos, extra = predict(t, t.model, **inputs, frame=tick)
            else:
                pos = positions[:, tick - 1]
            disp = physical(pos, t.stats["position"]) - coords
            yield tick, disp, None if extra is None else extra[:, 0 if t.tc else tick - 1]


class Scores:
    def __init__(self):
        self.sse = self.energy = self.count = 0
        self.peak = self.true_peak = -math.inf

    def add(self, estimate, truth):
        if not truth.numel():
            return
        ref = truth.double()
        delta = estimate.double() - ref
        if not torch.isfinite(delta).all():
            raise FloatingPointError("nonfinite physical value")
        self.sse += float(delta.square().sum())
        self.energy += float(ref.square().sum())
        self.count += ref.numel()
        self.peak = max(self.peak, float(estimate.max()))
        self.true_peak = max(self.true_peak, float(ref.max()))

    def result(self):
        if not self.count:
            return None
        return dict(relative_l2_pct=100 * math.sqrt(self.sse / self.energy) if self.energy else None,
                    rmse=math.sqrt(self.sse / self.count), maximum=self.peak,
                    true_maximum=self.true_peak, max_error=self.peak - self.true_peak,
                    abs_max_error=abs(self.peak - self.true_peak), count=self.count)


@torch.inference_mode()
def score_case(t, rid, displacement_only=False):
    from metric15 import metric

    a = checked_case(t, rid, "val")
    truth = a["targets"]["displacement"].to(t.device)
    mask = a["ar"]["body"].to(t.device)
    energy = sse = components = steps = 0
    scores = [Scores() for _ in range(4)]
    bound = getattr(t, "bound", None)
    for tick, disp, fields in predictions(t, a):
        # Sum metric15 components, not step percentages. Zero-reference steps still count.
        ref = truth[tick:tick+1]
        if ref[:, mask].any():
            row = metric(disp[None], ref, mask)
            energy += row["ref_mm2"]
            sse += row["sse_mm2"]
            components += row["components"]
        else:
            sse += float(disp[mask].double().square().sum())
            components += disp[mask].numel()
        steps += 1
        if displacement_only:
            continue
        valid, target = observed(a, tick, t.norm)
        normalized = fields[valid.to(t.device)] if t.lite else elements(fields, a["mesh"], valid)
        estimate = invert(normalized, t.norm)
        for k, factor in enumerate((1000., 100.)):
            scores[k].add(estimate[:, k].double() * factor, target[:, k].double() * factor)
            if bound is not None:  # never outside 0 ... largest value of the training designs
                inside = estimate[:, k].clamp(min=0).minimum(bound[k])
                scores[k + 2].add(inside.double() * factor, target[:, k].double() * factor)
    if not (energy > 0 and math.isfinite(sse + energy)):
        raise FloatingPointError("undefined or nonfinite displacement metric")
    result = dict(id=rid, steps=steps, relative_pct=100 * math.sqrt(sse / energy),
                  rmse_mm=math.sqrt(sse / components))
    if not displacement_only:
        result.update(von_mises_MPa=scores[0].result(), plastic_strain_pct=scores[1].result())
        if bound is not None:
            result.update(von_mises_MPa_bounded=scores[2].result(), plastic_strain_pct_bounded=scores[3].result())
    return result


def baseline(t):
    t.model.eval()
    return {rid: score_case(t, rid, True) for rid in t.meta["val"]}


def evaluate(t):
    t.model.eval()
    return [score_case(t, rid) for rid in t.meta["val"]]


def summary(cases):
    """Plain mean over the validation designs, like the main runs."""
    mean = lambda f: sum(map(f, cases)) / len(cases)  # noqa: E731
    out = dict(displacement_pct=mean(lambda r: r["relative_pct"]),
               displacement_mm=mean(lambda r: r["rmse_mm"]))
    for key in ("von_mises_MPa", "plastic_strain_pct", "von_mises_MPa_bounded", "plastic_strain_pct_bounded"):
        if key.endswith("bounded") and key not in cases[0]:
            continue
        if any(r.get(key) is None or r[key]["relative_l2_pct"] is None for r in cases):
            out[key] = None  # not defined, for example no plastic strain in a design
            continue
        out[key] = dict(relative_l2_pct=mean(lambda r: r[key]["relative_l2_pct"]),
                        rmse=mean(lambda r: r[key]["rmse"]),
                        abs_max_error=mean(lambda r: r[key]["abs_max_error"]))
    return out
