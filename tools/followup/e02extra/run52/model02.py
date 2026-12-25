"""One E02 trial on the 52-design pack, built the way the main run of the same model was built.

Used on the notebook (extra02.py) and on the CPU (try02.py)."""


def condition(p, app, model, folder, sha):
    """Main application of this model with the new training designs and what was fitted on them."""
    c, old = p["condition"], app["examples"]["E02"]
    assert c["meta"]["val"] == old["val"] and c["meta"]["group"] == old["group"]
    assert set(old["train"]) < set(c["meta"]["train"])
    assert c["profile"]["train_ids"] == c["unit"]["train_ids"] == c["meta"]["train"]
    assert c["statistics"]["train_ids"] == c["meta"]["train"]
    app["examples"]["E02"] = c["meta"]
    app["selection29"]["profiles"]["E02"] = c["profile"]
    if model == "geotransolver":
        app["target36"]["E02"] = c["unit"]
    elif model == "meshgraphnet_ar":
        app["statistics38"]["E02"] = c["statistics"]
    elif not model.startswith("lite-"):
        app["output_units38"]["E02"] = c["unit"]
    assert all(sha(folder / n) == h for n, h in c["meta"]["files"].items())


def make(app, spec, folder, device):
    model = spec["model"]
    if not model.startswith("lite-"):
        import lazy20

        lazy20.setup()
    import runner16
    from method29 import bind

    build = runner16.materialize
    if model == "meshgraphnet_ar":
        import adapt19

        build = adapt19.factory(build)
    meta = app["examples"]["E02"]
    trial = build(folder, spec, device, {"geometry": meta["geometry"]})
    assert all(trial.meta[k] == meta[k] for k in ("train", "val"))
    bind(trial, spec, app, meta)
    if model == "geotransolver":
        from unit36 import set_unit

        set_unit(trial.model.net, app["target36"]["E02"]["scale"])
    elif not model.startswith("lite-"):
        from unit38 import apply

        apply(trial, spec, app, meta)
    return trial
