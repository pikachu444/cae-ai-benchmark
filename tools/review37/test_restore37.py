"""Guard against silent changes in units, train-only scope or checkpoint role."""

import pytest
from restore37 import D, TASKS, UNITS, key, parameters, rd


@pytest.mark.parametrize("model,ex,seed,arm", TASKS)
def test_frozen_scale_and_source(model, ex, seed, arm):
    name = key(model, ex, seed, arm)
    path = D / "gpu" / name / "manifest.json"
    app = rd(path)
    spec = app["jobs"][name]
    ref, scale = parameters(app, path, spec)
    assert scale == (rd(UNITS)[ex]["scale"] if arm == "rms" else 1.0)
    assert ref["role"] == "main" and ref["model"] == model
    app["experiment"]["scale"] *= 2
    with pytest.raises(AssertionError):
        parameters(app, path, spec)


def test_rejects_unapproved_data_or_split():
    name = key(*TASKS[0])
    path = D / "gpu" / name / "manifest.json"
    for mode in ("extra", "overlap", "reordered", "code"):
        app = rd(path)
        spec = app["jobs"][name]
        meta = app["examples"][spec["ex"]]
        if mode == "extra":
            meta["files"]["extra.pt"] = "invalid"
        elif mode == "overlap":
            meta["val"].append(meta["train"][0])
        elif mode == "reordered":
            meta["train"].reverse()
        else:
            app["files"]["unit37.py"] = "invalid"
        with pytest.raises(AssertionError):
            parameters(app, path, spec)


@pytest.mark.parametrize("model", ("transolver", "meshgraphnet", "figconvunet"))
def test_only_adopted_model_can_restore_new_main(tmp_path, monkeypatch, model):
    import json
    import restore37 as replay

    probe = key(model, "E09", 41, "rms")
    path = D / "gpu" / probe / "manifest.json"
    app = rd(path)
    ref = app.pop("experiment")["reference"]
    spec = dict(ref, id="rms37-" + ref["id"])
    app["jobs"] = {spec["id"]: spec}
    monkeypatch.setattr(replay, "D", tmp_path)
    decision = tmp_path / (model + ".decision.json")
    app["output_units37"] = {"E09": rd(UNITS)["E09"]}
    for verdict in ("retain", "adopt"):
        decision.write_text(json.dumps({"decision": verdict}))
        app["revision37"] = dict(decision=replay.sha(decision), rule=replay.PIN, units=replay.sha(UNITS))
        if verdict == "retain":
            with pytest.raises(AssertionError):
                parameters(app, path, spec)
        else:
            assert parameters(app, path, spec) == (spec, rd(UNITS)["E09"]["scale"])
    app["output_units37"]["E09"]["scale"] = 1.0
    with pytest.raises(AssertionError):
        parameters(app, path, spec)
