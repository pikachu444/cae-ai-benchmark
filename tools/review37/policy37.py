"""Preregistered scope and model-level verdict. No search or sensitivity to later scores."""

import math
from context import V, sha, rd

D = V/"out/review37"
RULE = V/"docs/PROTOCOL37.md"
PIN = "44fb681cec43799a4e19ddc2d45132c432ad0ecbe99cb8d7c4ab5cf6aee3950c"
RATES = {"transolver": .0001, "meshgraphnet": .0008, "figconvunet": .0064}
REUSE = {(m,"E08") for m in RATES} | {("transolver","E09")}
EX = ("E09","E08")
LIMIT = 2640
TASKS = [(m,e,s,a) for m in RATES for s in (41,42) for e in EX for a in ("original","rms")
         if not (s==41 and a=="original" and (m,e) in REUSE)]


def key(model,ex,seed,arm):
    assert (model,ex,seed,arm) in TASKS
    return f"out37-{model}-{ex}-s{seed}-{arm}"


def protocol():
    audit = rd(D/"audit.json")
    assert sha(RULE)==PIN and len(TASKS)==20
    assert audit["source"]==sha(V/"tools/review37/targets37.py")
    assert audit["table"]==sha(D/"target-rms.csv") and audit["split"]=="train"
    assert audit["data"]==sha(V/"out/review36/units/training.json")


def verdict(model, records):
    assert len(records)==8 and len({r["run_id"] for r in records})==8
    index={(r["ex"],r["seed"],r["arm"]):r for r in records}
    pairs=[]
    for ex in EX:
        for seed in (41,42):
            a,b=(index[ex,seed,arm] for arm in ("original","rms"))
            for k in ("data","order","rate","cases","updates","model","batch","zero",
                      "train_mean","matched_mean","supervised_times"):
                assert a[k]==b[k], (model,ex,seed,k)
            assert (a["model"],a["batch"],a["updates"],a["rate"])==(model,1,8000,RATES[model])
            assert a["supervised_times"]==8000*({"E09":12,"E08":16}[ex])
            if seed!=41 or (model,ex) not in REUSE:
                assert a["initial"]==b["initial"] and a["initial"]
            else:
                assert a["initial"]=="seed41-procedure"
            old,new=a["case_pct"],b["case_pct"]
            assert math.isfinite(old+new) and old>0 and new>=0
            passed=new<=old*.95 and (ex!="E09" or new<b["matched_mean"])
            pairs.append(dict(ex=ex,seed=seed,original=old,rms=new,
                              gain=100*(1-new/old),passed=passed))
    return dict(model=model,pairs=pairs,decision="adopt" if all(p["passed"] for p in pairs) else "retain")
