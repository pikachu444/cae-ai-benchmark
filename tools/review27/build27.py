"""Use the original E08 Windows launcher, change only the pilot budget and the controlled feature."""

from pathlib import Path

from worker25 import score_source, windows_source

HERE = Path(__file__).resolve().parent


def shell():
    text = (HERE.parent / "review16/shell16.py").read_text()
    return (
        text.replace('spec["seed"] != 41', 'spec["seed"] not in (41,42)')
        .replace("random.Random(41)", 'random.Random(spec["seed"])')
        .replace("random.Random(141)", 'random.Random(100+spec["seed"])')
        .replace("torch.manual_seed(41)", 'torch.manual_seed(spec["seed"])')
    )


def adapter():
    ref = (HERE.parent / "review24/geo24.py").read_text()
    body = ref[ref.index("def signature(") : ref.index("def check():")]
    return (
        """import torch, hashlib, random, json
ARMS=("control","global_z","radii")
"""
        + body
        + """
def initialize(root,app,spec,device):
    from shell27 import Shell16
    assert spec["ex"] in ("E03","E10") and spec["model"]=="geotransolver"
    assert spec["role"]=="pilot" and spec["updates"]==800 and spec["rate"]==5e-5
    torch.set_float32_matmul_precision("highest")
    trial=Shell16(root/"cases",spec,device,{})
    weight=root/("initial27-"+str(spec["seed"])+".pt")
    loaded=torch.load(weight,map_location="cpu",weights_only=True)
    trial.model.load_state_dict(loaded,strict=True)
    del loaded
    init=signature(trial.model)
    for p in trial.model.parameters():
        if p.is_floating_point():
            assert p.dtype==torch.float32
    args=app["experiment"]
    queries=configure(trial,args["arm"],args["scales"])
    assert init==signature(trial.model)
    order=list(trial.pool)
    stream=random.Random(spec["seed"])
    schedule=[]
    while len(schedule)<800:
        stream.shuffle(order)
        schedule.extend(order)
    assert trial.order.getstate()==random.Random(spec["seed"]).getstate()
    digest=hashlib.sha256(json.dumps(schedule[:800]).encode()).hexdigest()
    assert digest==args["order"]
    if args.get("initial"):
        assert init==args["initial"]
    return trial,dict(initial=init,order=digest,radii=queries,seed=spec["seed"],arm=args["arm"],precision="fp32")
"""
    )


def worker():
    t = (
        windows_source()
        .replace("main25", "geo25")
        .replace("node25.py", "gpu27.py")
        .replace("approved25-", "approved27-")
        .replace("8000", "800")
        .replace('spec["role"] == "main"', 'spec["role"] == "pilot"')
        .replace('spec["seed"] == 41', 'spec["seed"] in (41,42)')
        .replace("len(trace) == 40", "len(trace) == 4")
        .replace("probe else 40", "probe else 4")
    )
    a = t.index("    trial = runner16.materialize(")
    b = t.index("    assert all(trial.meta", a)
    t = (
        t[:a]
        + """    from geo_fixed27 import initialize
    trial,checks=initialize(ROOT,package,spec,"cuda")
    if attempt:
        assert read(work/"initial.json")==json.loads(json.dumps(checks))
    else:
        atomic(work/"initial.json",checks)
"""
        + t[b:]
    )
    i = t.index('    if cmd == "prepare":')
    t = (
        t[:i]
        + """    if cmd=="dry":
        import os
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
        sys.path[:0]=[str(ROOT/"package/src"),str(VENDOR)]
        import torch
        torch.set_num_threads(1)
        assert not torch.cuda.is_available()
        import lazy20
        lazy20.setup()
        from geo_fixed27 import initialize
        spec=package["jobs"][args[0]]
        inputs(package,spec["ex"])
        trial,checks=initialize(ROOT,package,spec,"cpu")
        assert trial.samples==0
        print(json.dumps(checks))
        return 0
"""
        + t[i:]
    )
    assert "8000" not in t and "== 4" in t and "else 4)" in t
    return t


def verify():
    return (
        score_source()
        .replace("8000", "800")
        .replace('len(r["trace"]) == 40', 'len(r["trace"]) == 4')
    )
