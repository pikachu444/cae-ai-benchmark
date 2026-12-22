"""Isolated design-only transform shared by direct, per-frame and recurrent *dynamic* models."""

import hashlib, json, random
import torch


def feature(raw, profile):
    assert raw.ndim == 1
    loc = torch.tensor(profile["center"], dtype=torch.float64)
    sigma = torch.tensor(profile["scale"], dtype=torch.float64)
    varying = torch.tensor(profile["mask"], dtype=torch.bool)
    assert raw.shape == loc.shape == sigma.shape == varying.shape
    z = torch.where(varying, (raw.cpu().double() - loc) / (sigma + 1e-8), 0.0)
    assert torch.isfinite(z).all()
    return z.to(raw)


def attach(trial, profile, active):
    assert active in ("control", "global_z")
    if active == "control":
        return
    original = trial.case

    def physical_case(rid):
        item = original(rid)
        # Each load starts from the raw design. Never mutate the mesh, time, features or cached record.
        raw = item["params"]
        design = feature(raw, profile)
        assert torch.equal(raw, item["ar"]["design"])
        return dict(item, params=design, ar=dict(item["ar"], design=design))

    trial.case = physical_case


def signature(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def schedule(pool, seed, count):
    order = list(pool)
    stream = random.Random(seed)
    seq = []
    assert order
    while len(seq) < count:
        stream.shuffle(order)
        seq.extend(order)
    return hashlib.sha256(json.dumps(seq[:count]).encode()).hexdigest()


def initialize(root, app, spec, device):
    from shell29 import Shell16

    assert spec["ex"] in ("E03", "E10") and spec["model"] != "geotransolver"
    assert (
        spec["role"] == "pilot" and spec["updates"] == 800 and spec["seed"] in (41, 42)
    )
    torch.set_float32_matmul_precision("highest")
    cls = Shell16
    if spec["model"] == "meshgraphnet_ar":
        from timed29 import TimedShell

        cls = TimedShell
    trial = cls(root / "cases", spec, device, {})
    args = app["experiment"]
    attach(trial, args["scales"], args["arm"])
    initial = signature(trial.model)
    assert all(
        p.dtype == torch.float32
        for p in trial.model.parameters()
        if p.is_floating_point()
    )
    seed = spec["seed"]
    order = schedule(trial.pool, seed, 800)
    assert trial.order.getstate() == random.Random(seed).getstate()
    assert args["order"] == order and trial.samples == 0
    return trial, dict(
        initial=initial, order=order, seed=seed, arm=args["arm"], precision="fp32"
    )
