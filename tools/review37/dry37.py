"""No optimizer update. Verify signed input paths, paired generation and raw head units on CPU."""
import sys
import torch
from context import V, rd, now, sha, dump, commit
from policy37 import D, TASKS, key, REUSE
from check36 import Root
from shell16 import Shell16
from injection29 import signature
from method29 import bind
from local16 import data
from unit37 import initialize


@torch.no_grad()
def check():
    saved=rd(D/"prepared.json")
    info={}
    torch.set_num_threads(1)
    for t in TASKS:
        model,ex,seed,arm=t
        k=key(*t)
        path=D/"gpu"/k/"manifest.json"
        assert sha(path)==saved["tasks"][k]
        app=rd(path)
        ref=app["experiment"]["reference"]
        meta=app["examples"][ex]
        assert sha(data(ex)/(ex+".pt"))==meta["files"][ex+".pt"]
        trial,checks=initialize(Root(ex),app,app["jobs"][k],"cpu")
        assert all(trial.meta[n]==meta[n] for n in ("train","val"))
        if arm=="rms" and not (seed==41 and (model,ex) in REUSE):
            a=info[key(model,ex,seed,"original")]
            assert all(a[n]==checks[n] for n in ("initial","order","data"))
        if arm=="rms" and seed==41:
            old=Shell16(data(ex),ref,"cpu",meta["geometry"])
            bind(old,ref,app,meta)
            assert old.pool==trial.pool and old.order.getstate()==trial.order.getstate()
            assert checks["initial"]==signature(old.model)
            assert old.schedules[0].state_dict()==trial.schedules[0].state_dict()
            rid=meta["train"][0]
            assert sha(data(ex)/(rid+".pt"))==meta["files"][rid+".pt"]
            args=trial.inputs(trial.case(rid))
            orig=old.inputs(old.case(rid))
            assert all(torch.equal(args[n],orig[n]) for n in args)
            old.model.eval()
            trial.model.eval()
            if ex=="E09":
                xyz=args["x"][:,None,:]
                expected=xyz+checks["scale"]*(old.model(**orig)-xyz)
                measured=trial.model(**args)
                torch.testing.assert_close(expected,measured,atol=2e-6,rtol=2e-5)
                checks["max_difference"]=float((measured-expected).abs().max())
            del old
        assert trial.samples==0
        print(k,checks.get("max_difference"),flush=True)
        info[k]=checks
        del trial
    dump(D/"dry.json",dict(at=now(),source=sha(__file__),code=commit(),checks=info,
                           config=sha(D/"prepared.json")))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--cpu-only"]
    check()
