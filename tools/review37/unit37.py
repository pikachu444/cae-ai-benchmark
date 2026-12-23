"""Multiply only the backbone XYZ output before CrashReference adds initial position."""

import math
import random

MODELS = ("transolver","meshgraphnet","figconvunet")


def install(model, factor):
    # src/nemo8/models.py:104-115. FIG also returns an auxiliary global head.
    assert model.name in MODELS and factor>0 and math.isfinite(factor)
    backbone = model.net.net
    assert not hasattr(backbone, "_scale37")
    backbone._scale37 = factor
    if factor == 1:
        return

    def rescale(module, args, result):
        def scaled(values):
            assert values.shape[-1] == model.horizon*3
            return values * factor
        if model.name == "figconvunet":
            assert isinstance(result, (tuple,list))
            return (scaled(result[0]), *result[1:])
        return scaled(result)

    backbone.register_forward_hook(rescale)


def initialize(root,app,spec,device):
    from injection29 import signature, schedule, attach
    from shell37 import Shell16
    from method29 import active

    ex = spec["ex"]
    meta = app["examples"][ex]
    args = app["experiment"]
    base = args["reference"]
    assert ex in ("E08","E09") and spec["model"] in MODELS
    assert spec["role"]=="comparison" and spec["seed"] in (41,42)
    assert spec==dict(base,role="comparison",id=spec["id"],seed=spec["seed"])
    assert spec["updates"]==8000 and spec["batch"]==1
    assert args["arm"] in ("original","rms") and args["data"]==meta["files"][ex+".pt"]
    trial = Shell16(root/"cases",spec,device,meta["geometry"])
    profile = active(base,app["selection29"],meta)
    assert profile and profile["train_digest"]==args["data"]
    attach(trial,profile,"global_z")
    seed = spec["seed"]
    assert trial.labels==trial.horizon and trial.order.getstate()==random.Random(seed).getstate()
    order = schedule(trial.pool,seed,8000)
    assert order==args["order"] and trial.samples==0
    start = signature(trial.model)
    factor = args["scale"] if args["arm"]=="rms" else 1.
    install(trial.model,factor)
    assert start==signature(trial.model)
    return trial,dict(initial=start,order=order,seed=seed,arm=args["arm"],scale=factor,data=args["data"])
