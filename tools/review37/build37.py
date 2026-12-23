"""Build distinct locked review jobs. This step never starts a worker."""

import json, subprocess, uuid, sys, random, hashlib
from context import V, rd, dump, sha, now, commit
from revision36 import ROOT, APP, BOOK, SIGN, PLAN, PC, UNITS, metadata, sync
from build36 import sources as sources36, once, NODE, SSH
from policy37 import D, PIN, RATES, TASKS, REUSE, protocol, key, LIMIT

HERE = V/"tools/review37"
GPU = D/"gpu"
W = V/"out/review21"


def sources():
    protocol()
    original = sources36()
    worker = original["gpu36.py"].replace("gpu36.py","gpu37.py").replace("approved36-","approved37-")
    worker = once(worker,"from unit36 import initialize","from unit37 import initialize")
    worker = once(worker,'CLOCK=BASE / "clock36.json"','CLOCK=None')
    worker = once(worker,'    global CONFIG\n    CONFIG = ROOT / ("approved37-" + str(uuid.UUID(expected[:32])) + ".json")\n    package = manifest(expected)',
                  '    global CONFIG, CLOCK\n    CONFIG = ROOT / ("approved37-" + str(uuid.UUID(expected[:32])) + ".json")\n    package = manifest(expected)\n    CLOCK=BASE / (package["pc_owner"]+".clock37.json")')
    i = worker.index("        if not CLOCK.exists():")
    j = worker.index("        inputs(package",i)
    worker=worker[:i]+f'''        assert not CLOCK.exists() and ident.startswith("out37-")
        atomic(CLOCK,dict(start=time.time(),until=time.time()+{LIMIT},
               monotonic_until=time.monotonic()+{LIMIT},rule=package["experiment"]["rule"]))
'''+worker[j:]
    assert "10560" not in worker and "geo36-" not in worker
    return {"gpu37.py":worker,"unit37.py":(HERE/"unit37.py").read_text(),
            "shell37.py":original["shell36.py"]}


def remote(action,k,*args):
    assert k in {key(*t) for t in TASKS}
    return SSH+[" ".join([NODE.replace("gpu27.py","gpu37.py"),action,sha(GPU/k/"manifest.json"),k,*args])]


def order(meta,seed):
    rng=random.Random(seed)
    pool=[(rid,None) for rid in meta["train"]]
    seq=[]
    while len(seq)<8000:
        rng.shuffle(pool)
        seq.extend(pool)
    return hashlib.sha256(json.dumps(seq[:8000]).encode()).hexdigest()


def reference(model,ex):
    plan=rd(PLAN)
    k,=[n for n,v in plan.items() if (v["model"],v["ex"])==(model,ex)]
    row=rd(BOOK)["jobs"][k]
    assert row["spec"]==plan[k] and row["owner"]=="pc" and plan[k]["rate"]==RATES[model]
    if (model,ex) in REUSE:
        path=(PC if ex=="E08" else ROOT/"claims")/k/"manifest.json"
        assert row["stage"]=="verified" and sha(path)==row["manifest"]==rd(W/k/"run.json")["manifest"]
        pkg=rd(path)
        assert pkg["selection29"]==rd(APP)["selection29"] and pkg["jobs"]=={k:plan[k]}
        assert row["score"]["verified"]==sha(W/k/"verified.json")
    else:
        assert row["stage"]=="reserved" and not row.get("run_id")
    return plan[k],row


def manifest(task,assets,session,launcher):
    model,ex,seed,arm=task
    k=key(*task)
    ref,row=reference(model,ex)
    base=rd(APP)
    meta=metadata(ex)
    scale=rd(UNITS)[ex]
    assert scale["train_ids"]==meta["train"] and meta["files"][ex+".pt"]==scale["data"]
    assert set(meta["files"])=={rid+".pt" for rid in [ex,*meta["train"],*meta["val"]]}
    if (model,ex) in REUSE:
        path=(PC if ex=="E08" else ROOT/"claims")/ref["id"]/"manifest.json"
        previous=rd(path)
        assert meta==previous["examples"][ex]
        assert all(previous["files"][n]==h for n,h in base["files"].items())
    exp=dict(arm=arm,reference=ref,rule=PIN,order=order(meta,seed),data=scale["data"],scale=scale["scale"])
    base.pop("run_id",None)
    spec=dict(ref,id=k,role="comparison",seed=seed)
    base.update(jobs={k:spec},session=session,pc_owner=k,launcher=launcher,
                experiment=exp,examples={ex:meta},policy="live25")
    base["files"].update(rd(ROOT/"installed.json")["files"])
    base["files"].update(assets)
    assert base["files"]["package/src/shell16.py"]==sha(V/"tools/review16/shell16.py")
    return base


def verify():
    info=rd(D/"prepared.json")
    assert info["rule"]==PIN and sha(SIGN)==info["parent"]
    assert sha(PLAN)==rd(SIGN)["roster"] and sha(APP)==rd(SIGN)["application"]
    assert sha(PC/"verify25.py")==rd(PC/"setup.json")["verify"]
    for name,text in sources().items():
        assert (D/name).read_text()==text and info["assets"][name]==sha(D/name)
    assert info["tasks"]=={key(*t):sha(GPU/key(*t)/"manifest.json") for t in TASKS}
    return info


def prepare():
    protocol()
    assert not (D/"prepared.json").exists()
    assets={}
    paths=[]
    for name,text in sources().items():
        compile(text,name,"exec")
        path=D/name
        if not path.exists():path.write_text(text)
        assert path.read_text()==text
        assets[name]=sha(path)
        paths.append(path)
    tasks={}
    for task in TASKS:
        k=key(*task)
        path=GPU/k/"manifest.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        session=rd(path)["session"] if path.exists() else str(uuid.uuid4())
        pkg=manifest(task,assets,session,commit())
        if not path.exists():dump(path,pkg)
        assert rd(path)==pkg
        tasks[k]=sha(path)
        approved=D/("approved37-"+str(uuid.UUID(tasks[k][:32]))+".json")
        if not approved.exists():approved.write_bytes(path.read_bytes())
        assert sha(approved)==tasks[k]
        paths.append(approved)
    sync(paths)
    dump(D/"prepared.json",dict(at=now(),assets=assets,rule=PIN,parent=sha(SIGN),
                                code=commit(),tasks=tasks,source=sha(__file__)))
    verify()


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--prepare"]
    prepare()
