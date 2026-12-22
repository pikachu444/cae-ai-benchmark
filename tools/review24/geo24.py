"""Two matched one-factor Geo experiments; no changes to the E08 trainer or held-out split."""

import argparse, hashlib, math, statistics, time, uuid, platform, gc
from context import V, record, rd, sha, table, dump, now, rows
import torch
from local16 import data
from shell16 import Shell16
from nemo8.reference import standard
from scales24 import OUT as SCALES

Q = V / "out/review24"
PILOT = Q / "geo"
ARMS = ("control", "global_z", "radii")


def options(ex, arm):
    assert ex in ("E03", "E10") and arm in ARMS
    selected = V / "out/review16/decision/selected.json"
    spec = dict(
        id=f"geo24-{ex}-{arm}",
        model="geotransolver",
        track="p1_dynamic",
        ex=ex,
        role="pilot",
        batch=1,
        seed=41,
        updates=800,
        rate=rd(selected)["rates"]["geotransolver"],
    )
    assert spec["rate"] == 5e-5
    return spec


def signature(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def configure(trial, arm, profile):
    from physicsnemo.nn.module.ball_query import BQWarp

    assert arm in ARMS and not hasattr(trial, "experiment_arm")
    trial.experiment_arm = arm

    balls = [m for m in trial.model.net.modules() if isinstance(m, BQWarp)]
    assert sorted(set((b.radius, b.neighbors_in_radius) for b in balls)) == [
        (0.05, 8),
        (0.25, 32),
    ]
    if arm == "global_z":
        original = trial.inputs
        center = torch.tensor(profile["center"], dtype=torch.float64)
        scale = torch.tensor(profile["scale"], dtype=torch.float64)
        mask = torch.tensor(profile["mask"])

        def inputs(case):
            fields = original(case)
            raw = fields["design"]
            z = torch.where(mask, (raw.cpu().double() - center) / (scale + 1e-8), 0.0)
            fields["design"] = z.to(raw)
            return fields

        trial.inputs = inputs
    elif arm == "radii":
        # BQWarp.forward forwards the two radius values, no trained weight or neighbor cap changes.
        new = profile["radii"]
        assert 0 < new[0] <= new[1]
        for b in balls:
            b.radius = new[0] if b.neighbors_in_radius == 8 else new[1]
    else:
        assert arm == "control"
    return sorted(set((b.radius, b.neighbors_in_radius) for b in balls))


def check():
    if any(
        (d / "STOP").exists()
        for d in (PILOT, Q, V / "out/review10", V / "out/review21")
    ):
        raise InterruptedError("stop requested")


def baseline(ex, validation):
    d = V / "out/review16/baselines" / ex
    assert rd(d / "verified.json")["details"] == sha(d / "cases.csv")
    lines = rows(d / "cases.csv")
    result = {}
    for name in ["zero", "train_mean", "matched_mean"]:
        v = {r["id"]: float(r["relative_pct"]) for r in lines if r["model"] == name}
        assert set(v) == set(validation) and len(v) == len(validation)
        result[name] = statistics.mean(v.values())
    return result


def run(ex, arm):
    import physicsnemo

    assert physicsnemo.__version__ == "2.3.0" and not torch.cuda.is_available()
    check()
    route = rd(Q / "lane.json")["models"]["geotransolver"]
    if route["stage"] == "investigate":
        raise InterruptedError("diagnose E08 before further Geo runs")
    spec = options(ex, arm)
    scenario = PILOT / ex / arm
    prof = rd(SCALES / (ex + ".json"))
    assert prof["train_digest"] == sha(data(ex) / (ex + ".pt"))
    paths = [V / "tools/review16" / f for f in ("shell16.py", "shared16.py")] + [
        V / "conf/nemo8.json",
        V / "src/nemo8/reference.py",
        V / "src/nemo8/models.py",
    ]
    cfg = record(
        scenario,
        dict(
            spec=spec,
            arm=arm,
            inputs=sha(SCALES / (ex + ".json")),
            sources={p.name: sha(p) for p in paths},
            machine="Oracle " + platform.machine(),
            torch=str(torch.__version__),
            precision="fp32",
            threads=torch.get_num_threads(),
            session=rd(PILOT / ex / "session.json")["id"],
            run_id=str(uuid.uuid4()),
            clock_ms=2,
        ),
    )
    t = Shell16(data(ex), spec, "cpu", {})
    init = signature(t.model)
    pairs = configure(t, arm, prof)
    assert signature(t.model) == init
    if arm != "control":
        assert rd(PILOT / ex / "control/initial.json")["initial"] == init
    ref = baseline(ex, t.meta["val"])
    sample = t.case(t.meta["train"][0])
    inp = t.inputs(sample)
    assert torch.isfinite(inp["design"]).all()
    torch.testing.assert_close(
        inp["x"], standard(sample["mesh"].coords, t.stats["position"])
    )
    assert torch.equal(inp["local"], sample["route"]["shared"])
    assert torch.equal(inp["design"], sample["params"]) == (arm != "global_z")
    dump(scenario / "initial.json", dict(initial=init, queries=pairs, baselines=ref))
    losses = []
    start = time.monotonic()
    for step in range(1, 801):
        check()
        value = t.update(step)
        assert math.isfinite(value)
        losses.append(value)
        if step in (1, 5) or step % 10 == 0:
            elapsed = time.monotonic() - start
            dump(
                scenario / "progress.json",
                dict(
                    step=step,
                    elapsed=elapsed,
                    at=now(),
                    objective=statistics.mean(losses[-10:]),
                    lr=t.opts[0].param_groups[0]["lr"],
                ),
            )
    assert t.samples == t.supervised == 800
    torch.save(
        dict(state=t.model.state_dict(), updates=800, config=cfg["config_sha256"]),
        scenario / "weights.pt",
    )
    # Use the existing metric and implementation, in validation mode, without test data.
    t.model.eval()
    from importlib.util import spec_from_file_location, module_from_spec

    metric_path = V / "out/review20/oracle/package/src/metric15.py"
    assert (
        sha(metric_path)
        == rd(V / "out/review22/approved22.json")["files"]["package/src/metric15.py"]
    )
    loader = spec_from_file_location("common_metric", metric_path)
    mod = module_from_spec(loader)
    loader.loader.exec_module(mod)
    values = []
    with torch.inference_mode():
        for rid in t.meta["val"]:
            pred, truth, mask = t.field(rid, check)
            scores = mod.metric(pred, truth, mask)
            values.append(dict(id=rid, **scores))
    table(scenario / "cases.csv", values)
    summary = dict(
        machine=cfg["config"]["machine"],
        ex=ex,
        arm=arm,
        updates=step,
        elapsed=elapsed,
        case_pct=statistics.mean(x["relative_pct"] for x in values),
        case_mm=statistics.mean(x["rmse_mm"] for x in values),
        **ref,
        config=cfg["config_sha256"],
        initial=init,
        weights=sha(scenario / "weights.pt"),
        detail=sha(scenario / "cases.csv"),
        at=now(),
    )
    dump(scenario / "verified.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("example", choices=["E03", "E10"])
    ex = parser.parse_args().example
    torch.set_num_threads(1)
    (PILOT / ex).mkdir(exist_ok=False, parents=True)
    dump(PILOT / ex / "session.json", dict(id=str(uuid.uuid4()), at=now(), order=ARMS))
    for variant in ARMS:
        run(ex, variant)
        gc.collect()
