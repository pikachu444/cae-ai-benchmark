"""Differentiate input sensitivity from predictive skill. Probe one physical channel at a time."""

import json, math
import torch
from context import V, rd, record, table, dump, sha, now, rows
from local16 import data
from shell16 import Shell16
from shared16 import vector_names, PARAM_SCALES
from adapt19 import TimedShell, conditioned
from dynamic10 import frame
from nemo8.reference import physical
from scales24 import OUT as SCALES

ROOT = V / "out/review24"
MODELS = ("lite-5M", "lite-29M", "meshgraphnet_ar", "figconvunet", "geotransolver")
EX = "E08"
RID = "E08_0007"


def readout(t, a, global_vector, local):
    """Compare x,y,z displacement in mm on the same body at the first common 2 ms query."""
    j = 4
    if t.ar:
        g = dict(a["ar"], design=global_vector, local=local)
        r = conditioned(
            dict(g, previous=g["before"], current=g["reference"]), 0, t.horizon
        )
        next_pos, _ = t.model.advance(r, t.cal)
        result = (next_pos - g["reference"]) * g["scale"]
    elif t.lite:
        s = frame(dict(a, params=global_vector), j)
        result = t.norm.physical(
            t.model(s, t.norm, dict(a["route"], shared=local)), s.time
        )["displacement"]
    else:
        inputs = dict(t.inputs(a), design=global_vector, local=local)
        out = t.model(**inputs, frame=j if t.tc else None)
        pos = out if t.tc else out[:, j - 1]
        result = physical(pos, t.stats["position"]) - a["mesh"].coords
    assert result.shape == a["mesh"].coords.shape and torch.isfinite(result).all()
    return result[a["ar"]["body"]].double()


def variants(raw, g, local, part):
    names = vector_names(EX)
    for k in ["velocity", "friction", "pole_x", "panel_gap", "gauge_mm_3", "mass"]:
        idx = names.index(k)
        orig = float(g[idx])
        expected = (
            raw[k] / PARAM_SCALES[k] if k in PARAM_SCALES else raw["beam_thickness"]
        )
        assert math.isclose(expected, orig, rel_tol=2e-5)
        g1 = g.clone()
        g1[idx] *= 1.1
        yield k, g1, local
    assert part.any()
    l = local.clone()
    l[part, 0] *= 1.1
    yield "node_gauge_3", g, l
    mat = local.clone()
    assert torch.allclose(mat[part, 2], torch.ones_like(mat[part, 2]))
    mat[part, 2] = 0
    mat[part, 3] = 1
    yield "node_material_3", g, mat


def test(model):
    run = ROOT / "wiring" / model
    spec = rd(ROOT / "lane.json")["models"][model]["spec"]
    assert spec["ex"] == EX and spec["seed"] == 41
    profile = rd(SCALES / (EX + ".json"))
    ids = [r for r in rows(V / "conf/index.csv") if r["run_id"] == RID]
    assert len(ids) == 1
    raw = json.loads(ids[0]["params"])
    cfg = record(
        run,
        dict(
            spec=spec,
            rid=RID,
            mode="initialization",
            machine="Oracle CPU",
            query_ms=2,
            split=profile["train_digest"],
            input_scales=sha(SCALES / (EX + ".json")),
            torch=str(torch.__version__),
        ),
    )
    klass = TimedShell if model == "meshgraphnet_ar" else Shell16
    t = klass(data(EX), spec, "cpu", {})
    t.model.eval().requires_grad_(False)
    assert RID in t.meta["val"]
    a = t.case(RID)
    a["targets"] = {}
    g = a["params"]
    local = a["route"]["shared"]
    assert g.shape == (27,) and local.shape == (len(a["mesh"].coords), 27)
    assert torch.isfinite(g).all() and torch.isfinite(local).all()
    part = a["mesh"].node_part == 3
    values = []
    with torch.inference_mode():
        ref = readout(t, a, g, local)
        rms = ref.square().mean().sqrt().item()
        assert rms > 0

        def delta(value):
            return 100 * float((value - ref).norm() / ref.norm())

        noise = delta(readout(t, a, g, local))
        for key, design, channels in variants(raw, g, local, part):
            out = readout(t, a, design, channels)
            diff = delta(out)
            assert math.isfinite(diff)
            values.append(
                dict(
                    model=model,
                    variable=key,
                    reference_rms_mm=rms,
                    repeat_pct=noise,
                    effect_pct=diff,
                    changed=diff > max(10 * noise, 1e-8),
                    input_min=float(g.min()),
                    input_max=float(g.max()),
                )
            )
            table(run / "changes.csv", values)
            print(now(), model, key, diff, noise, flush=True)
    assert set(profile["varying"]) <= set(v["variable"] for v in values)
    dump(
        run / "verified.json",
        dict(
            at=now(),
            sha=sha(run / "changes.csv"),
            count=len(values),
            changed=sum(v["changed"] for v in values),
            config=cfg["config_sha256"],
        ),
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    assert len(sys.argv) == 2 and sys.argv[1] in MODELS
    test(sys.argv[1])
