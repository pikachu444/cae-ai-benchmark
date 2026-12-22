"""Read the signed experiment decision from the same manifest as code and train/val data."""


def active(spec, method, meta):
    assert spec["role"] == "main" and (
        spec["updates"],
        spec["batch"],
        spec["seed"],
    ) == (8000, 1, 41)
    key, ex, model = spec["id"], spec["ex"], spec["model"]
    assert method["jobs"][key] == spec
    changed = key in method["scaled"]
    assert method["decisions"][model] in ("retain", "adopt")
    if spec["track"] in ("p1_static", "p2_phone"):
        assert not changed and ex in ("E8", "E9", "09")
        return None
    assert spec["track"] in ("p1_dynamic", "p2_collision")
    assert changed == (method["decisions"][model] == "adopt")
    if not changed:
        return None
    p = method["profiles"][ex]
    assert p["ex"] == ex and p["train_ids"] == meta["train"]
    assert not set(p["train_ids"]).intersection(meta["val"])
    assert p["train_digest"] == meta["files"][ex + ".pt"]
    assert (
        len(p["center"])
        == len(p["scale"])
        == len(p["mask"])
        == (34 if ex in ("01", "02") else 27)
    )
    return p


def bind(trial, spec, package, meta):
    p = active(spec, package["selection29"], meta)
    if p is not None:
        from injection29 import attach

        assert trial.samples == 0 and trial.ex == spec["ex"]
        attach(trial, p, "global_z")
