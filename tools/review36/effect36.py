"""Describe within-case changes on validation, without introducing another selection metric."""

import hashlib
import math
import sys
import torch
from context import rows, rd, sha, table, now, dump, commit
from policy36 import ROOT as D, key
from replay36 import job, data, moments
from dynamic10 import load_case
from aggregate36 import summarize


def groups(u, y, parts, mask):
    assert u.shape==y.shape and u.shape[2]==3
    yield "all",0,moments(u[:,mask],y[:,mask])
    for i in range(len(u)):
        yield "ms",2*i+2,moments(u[i,mask],y[i,mask])
    for v in parts[mask].unique():
        m=(parts==v)&mask
        yield "part",int(v),moments(u[:,m],y[:,m])


def sample(ex,seed,arm):
    if seed==41 and arm=="original":
        folder,_,manifest,_,meta=job(ex)
    else:
        folder=D/"gpu"/key(ex,seed,arm)
        manifest=folder/"manifest.json"
        meta=rd(manifest)["examples"][ex]
        assert sha(folder/"verified.json")==rd(folder/"receipt.json")["proof"]
    assert rd(folder/"run.json")["manifest"]==sha(manifest)
    verified=rd(folder/"verified.json")
    assert verified["result"]==sha(folder/"result.json")
    assert sha(folder/"fields.pt")==rd(folder/"result.json")["fields_sha256"]
    saved=torch.load(folder/"fields.pt",map_location="cpu",weights_only=True,mmap=True)
    assert list(saved)==meta["val"] and not set(saved)&set(meta["train"])
    totals={}
    rel={}
    for rid,pred in saved.items():
        assert sha(data(ex)/(rid+".pt"))==meta["files"][rid+".pt"]
        raw=load_case(data(ex),rid)
        mask=raw["ar"]["body"]
        y=raw["targets"]["displacement"][4::4]
        assert pred["ticks"]==list(range(2,len(y)*2+1,2))
        assert pred["mask"]==hashlib.sha256(mask.numpy().tobytes()).hexdigest()
        for axis,level,r in groups(pred["u_mm"],y,raw["mesh"].node_part,mask):
            totals.setdefault((axis,level),[]).append(r)
            if axis=="all":
                rel[rid]=100*math.sqrt(r["sse"]/r["ref"])
    assert abs(sum(rel.values())/len(rel)-verified["scored"]["case_pct"])<1e-6
    return {k:summarize(v) for k,v in totals.items()},rel


def effects(ex,seed):
    a,u=sample(ex,seed,"original")
    b,v=sample(ex,seed,"rms")
    assert list(a)==list(b) and list(u)==list(v)
    out=[]
    for axis,n in a:
        p,q=a[axis,n],b[axis,n]
        assert p["ref"]==q["ref"]
        row=dict(ex=ex,seed=seed,axis=axis,level=n)
        for field in ("pooled_pct","rmse","amp","z_frac"):
            row[field+"_original"]=p[field]
            row[field+"_rms"]=q[field]
        out.append(row)
    return out,dict(ex=ex,seed=seed,n=len(u),lower=sum(v[k]<u[k] for k in u),
                    min_change_pp=min(u[k]-v[k] for k in u),max_change_pp=max(u[k]-v[k] for k in u))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--observed"]
    torch.set_num_threads(1)
    totals,designs=[],[]
    for ex in ("E09","E07"):
        for seed in (41,42):
            if not (D/"gpu"/key(ex,seed,"rms")/"receipt.json").exists():continue
            by_group,counts=effects(ex,seed)
            totals+=by_group
            designs.append(counts)
            print(counts,flush=True)
    table(D/"effects.csv",totals)
    table(D/"designs.csv",designs)
    dump(D/"effects.json",dict(at=now(),code=commit(),source=sha(__file__),
                               files={p:sha(D/p) for p in ("effects.csv","designs.csv")}))
