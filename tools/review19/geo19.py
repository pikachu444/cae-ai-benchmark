"""Probe the trained 800-update Geo network. Inputs are never inferred from the responses."""

import json
from dataclasses import replace

import torch
from gate16 import SEARCH, R, read_scores
from local16 import data
from shared16 import LOCAL, PARAM_SCALES, common
from shell16 import Shell16, loss, physical, standard

from context import V, commit, dump, now, rd, record, rows, sha, table

OUT = V / "out/review19/geo"
EXAMPLES = {"E03": "E03_0079", "E07": "E07_0007", "E10": "E10_0005"}


def replay(ex, rid):
    wave = SEARCH if ex != "E07" else "cae-v16-rest"
    model = "geotransolver"
    rate = rd(V / "out/review16/decision/selected.json")["rates"][model]
    (row,) = [
        r
        for r in read_scores(wave)
        if r["ex"] == ex and r["model"] == model and float(r["rate"]) == rate
    ]
    root = R / wave / "received"
    note = rd(root / (row["id"] + ".json"))
    weights = root / (row["id"] + ".pt")
    assert sha(weights) == note["checkpoint_sha256"]
    ckpt = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    assert ckpt["updates"] == 800 and ckpt["config_sha256"] == row["config"]
    trial = Shell16(data(ex), ckpt["spec"], "cpu", {})
    assert rid in trial.meta["val"]
    net = trial.model
    net.load_state_dict(ckpt["state"], strict=True)
    net.eval().requires_grad_(False)
    a = trial.case(rid)
    mesh = a["mesh"]
    mask = a["ar"]["body"]
    coords = mesh.coords
    frame = 4 * max(1, trial.horizon // 8)
    truth = a.pop("targets")["displacement"][frame]
    inp = trial.inputs(a)
    x, d, l = inp["x"], inp["design"], inp["local"]
    source = next(
        json.loads(v["params"])
        for v in rows(V / "conf/index.csv")
        if v["run_id"] == rid
    )
    for k, (name, scale) in enumerate(PARAM_SCALES.items()):
        if name in source:
            assert abs(d[k].item() * scale - source[name]) < 2e-4, (name, source[name])
    for i in mesh.part_id.unique():
        torch.testing.assert_close(
            d[18 + i], mesh.thickness[mesh.part_id == i].mean(), rtol=1e-4, atol=1e-5
        )
    torch.testing.assert_close(l[:, 0:1], a["thickness"])
    torch.testing.assert_close(l[:, 1:5].sum(-1), torch.ones(len(x)))
    assert x.shape == (len(mask), 3) and d.shape == (27,) and l.shape == (len(x), LOCAL)
    d.requires_grad_()
    l.requires_grad_()
    seen = {}

    def global_hook(_, args, out):
        assert args[0].shape == (1, 1, 27)
        torch.testing.assert_close(args[0][0, 0], d)
        seen["global"] = list(out.shape)

    def local_hook(_, args):
        y = args[0]
        assert y.shape == (1, len(x), 31)
        torch.testing.assert_close(y[0, :, :3], x)
        torch.testing.assert_close(
            y[0, :, 3], x.new_full((len(x),), (frame - 1) / trial.horizon)
        )
        torch.testing.assert_close(y[0, :, 4:], l)
        seen["local"] = list(y.shape)

    (tokenizer,) = [
        m for name, m in net.net.named_modules() if name.endswith(".global_tokenizer")
    ]
    h1 = tokenizer.register_forward_hook(global_hook)
    h2 = net.net.preprocess[0].register_forward_pre_hook(local_hook)
    estimate = net(**inp, frame=frame)
    h1.remove()
    h2.remove()
    assert len(seen) == 2
    obj = loss(estimate, standard(coords + truth, trial.stats["position"]))
    gd, gl = torch.autograd.grad(obj, (d, l))
    gradients = {
        "global_params": gd[:19].norm().item(),
        "global_gauges": gd[19:].norm().item(),
        "node_thickness": gl[:, 0].norm().item(),
        "node_material": gl[:, 1:5].norm().item(),
    }
    assert all(v > 0 for v in gradients.values()) and all(
        torch.isfinite(v).all() for v in (gd, gl)
    )

    def displacement(z):
        return physical(z.detach(), trial.stats["position"]) - coords

    ref = displacement(estimate)
    path = root / (row["id"] + ".fields.pt")
    assert sha(path) == row["fields"]
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)[rid][
        "u_mm"
    ][frame // 4 - 1]
    gpu = 100 * (ref - saved)[mask].norm() / saved[mask].norm()
    assert float(gpu) < 0.25

    def evaluate(vector, nodes):
        with torch.inference_mode():
            other = displacement(net(x, nodes, vector, frame=frame))
        diff = (other - ref)[mask].double()
        return float(100 * diff.norm() / ref[mask].double().norm())

    repeat = evaluate(d, l)
    delta = {}
    for key in ("velocity", "mass", "friction"):
        v = d.detach().clone()
        k = list(PARAM_SCALES).index(key)
        v[k] *= 1.10
        assert v[k] != d[k] and gd[k].abs() > 0
        delta[key] = evaluate(v, l)
    for field in ["thickness", "material"]:
        t = mesh.thickness.clone()
        m = mesh.material_id.clone()
        if field == "thickness":
            t[mesh.part_id == 1] *= 1.1
        else:
            assert (m[mesh.part_id == 1] == 1).all()
            m[mesh.part_id == 1] = 2
        v, nodes = common(
            replace(mesh, thickness=t, material_id=m),
            d[:19].detach(),
            a["route"]["barrier"],
            a["ar"]["type"],
            a["ar"]["free"],
        )
        delta[field] = evaluate(v, nodes)
    assert all(v > max(1e-8, repeat * 10) for v in delta.values()), (repeat, delta)
    return dict(
        ex=ex,
        rid=rid,
        query_ms=frame * 0.5,
        objective=float(obj.detach()),
        lr=rate,
        **gradients,
        repeat_pct=repeat,
        device_pct=float(gpu),
        **delta,
        global_shape=str(seen["global"]),
        local_shape=str(seen["local"]),
        config=row["config"],
        checkpoint=sha(weights),
    )


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    record(
        OUT,
        dict(
            val=EXAMPLES,
            perturbation=1.1,
            part=1,
            material="DP590 to Al6061-T6",
            frame="nearest lower even ms to midpoint",
        ),
    )
    results = []
    for ex, rid in EXAMPLES.items():
        r = replay(ex, rid)
        results.append(r)
        table(OUT / "diagnostic.csv", results)
        print(now(), r, flush=True)
    dump(
        OUT / "verified.json",
        dict(
            at=now(),
            commit=commit(),
            source=sha(__file__),
            scores=sha(OUT / "diagnostic.csv"),
            count=len(results),
        ),
    )
