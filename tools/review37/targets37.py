"""Compute input-independent, dimensionless regression targets on frozen training IDs."""
from collections import defaultdict
from math import sqrt, isclose
import sys
import torch
from context import V, rd, dump, table, sha, now, commit
from local16 import data
from dynamic10 import load_case
from armadillo.config import load
from armadillo.fields import body
from ar9 import pair
from nemo8.autoregressive import targets
from nemo8.reference import standard
from trainunits36 import target

D = V/"out/review37"
UNITS = V/"out/review36/units/training.json"


class RMS:
    def __init__(self):
        self.total, self.count = 0., 0

    def add(self, x):
        x = x.double()
        assert torch.isfinite(x).all()
        self.total += x.square().sum().item()
        self.count += x.numel()

    def value(self):
        assert self.count
        return sqrt(self.total/self.count)


def lite(u, norm, solid):
    mean, scale = norm["mu"], norm["s"]
    if solid:
        assert len(scale)==1 and scale[0] > 0
        return (u.double()-mean[0].double())/scale[0].double()
    mean, scale = mean[1:len(u)+1], scale[1:len(u)+1]
    assert len(u)==len(mean)==len(scale) and (scale>0).all()
    return (u.double()-mean[:,None].double())/scale[:,None,None].double()


def audit(ex, info):
    stats = defaultdict(RMS)
    folder = data(ex)
    hashes = rd(folder/"ready.json")
    name = ex+".pt"
    assert info["data"] == sha(folder/name) == hashes[name]
    cfg = torch.load(folder/name, map_location="cpu",weights_only=True)
    assert info["train_ids"]==cfg["train"] and not set(cfg["train"])&set(cfg["val"])
    solid = info["solid"]
    rules = load("lite-5M")
    assert rules["grid_ms"]==.5
    for rid in cfg["train"]:
        assert sha(folder/(rid+".pt")) == hashes[rid+".pt"]
        if solid:
            item = torch.load(folder/(rid+".pt"),weights_only=True,mmap=True,map_location="cpu")
            stats["direct"].add(target(item,cfg["stats"],True))
            stats["lite"].add(lite(item["u"],cfg["norm"],True))
            continue
        item = load_case(folder,rid)
        g, u = item["ar"], item["targets"]["displacement"]
        mask = g["body"]
        assert torch.equal(mask,body(item["mesh"],rules))
        assert len(u)-1 == cfg.get("lengths",{}).get(rid,cfg["horizon"])
        stats["direct"].add(target(item,cfg["stats"],False))
        stats["direct_all"].add(u[1:].double()/cfg["stats"]["position"][1].double())
        stats["lite"].add(lite(u[1:,mask],cfg["norm"],False))
        for j in range((len(u)-1)//4):
            r = pair(g,u,j)
            d = targets(r["previous"],r["current"],r["future"])
            z = standard(d,cfg["calibration"]["output"])
            free = g["normal"][:,None]&g["free"]
            stats["ar_free"].add(z[free])
            stats["ar_body"].add(z[free&mask[:,None]])
            stats["ar_cal"].add(z[g["normal"]])
    fields = {name:moment.value() for name,moment in stats.items()}
    assert isclose(fields["direct"],info["scale"],rel_tol=1e-10)
    assert stats["lite"].count==info["n"]==stats["direct"].count
    return dict(ex=ex,n=len(cfg["train"]),direct=fields["direct"],
                direct_all=fields.get("direct_all",fields["direct"]),lite=fields["lite"],
                ar_free=fields.get("ar_free"),ar_body=fields.get("ar_body"),ar_cal=fields.get("ar_cal"))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--train-only"]
    torch.set_num_threads(1)
    units = rd(UNITS)
    results = []
    order = ["E09","E07","E08","E10","E02","E8","E9","01","02","09"]
    for ex in order+sorted(set(units)-set(order)):
        rec = audit(ex, units[ex])
        results.append(rec)
        print(now(),rec,flush=True)
    assert len(results)==15
    table(D/"target-rms.csv",results)
    dump(D/"audit.json",dict(at=now(),split="train",code=commit(),source=sha(__file__),
                             data=sha(UNITS),table=sha(D/"target-rms.csv")))
