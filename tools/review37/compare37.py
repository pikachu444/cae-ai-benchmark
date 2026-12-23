"""One-at-a-time, development-only comparisons at authenticated notebook handoffs."""

import json
import os
import subprocess
import sys
import time
import traceback
from context import V, rd, dump, sha, table, now, commit
from policy37 import D, PIN, RATES, TASKS, REUSE, protocol, key, verdict
from build37 import GPU, HERE, PC, W, BOOK, ROOT, PLAN, reference, verify, remote
from hold37 import REASON
from pair25 import baselines
from continue34 import signed
from revision36 import stamp
from lane25 import locked
import series27 as lane

SCORES=("case_pct","case_mm","zero","train_mean","matched_mean")
PROOF=D/"admission.json"


def anchor(model,ex):
    assert (model,ex) in REUSE
    spec,j=reference(model,ex)
    w=W/spec["id"]
    pilot=rd(GPU/key(model,ex,41,"rms")/"manifest.json")
    exp=pilot["experiment"]
    assert exp["reference"]==spec
    score=j["score"]
    proof=rd(w/"verified.json")
    assert proof["result"]==sha(w/"result.json") and proof["config"]==sha(w/"run.json")
    r=rd(w/"result.json")
    assert r["spec"]==spec and r["run_id"]==score["run_id"] and score["updates"]==8000
    val=pilot["examples"][ex]["val"]
    assert [c["id"] for c in r["validation"]]==val
    assert all(score[n]==proof["scored"][n] for n in SCORES)
    return dict(**spec,arm="original",run_id=score["run_id"],proof=score["verified"],
                initial="seed41-procedure",data=exp["data"],order=exp["order"],
                cases=",".join(val),supervised_times=r["supervised_times"],config=proof["config"],
                wall_s=score["wall_s"],session=r["session"],scale=1.,
                **{n:score[n] for n in SCORES})


def collect(k):
    work=GPU/k
    manifest=work/"manifest.json"
    pkg=rd(manifest)
    start=rd(work/"started.json")
    assert start["session"]==pkg["session"] and start["manifest"]==sha(manifest)
    if not (work/"verified.json").exists():
        lane.fetch(k)
        assert rd(work/"run.json")==start
        assert sha(PC/"verify25.py")==rd(PC/"setup.json")["verify"]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",
                 OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYTHONPATH=str(V/"tools/review16")+":"+os.environ["TORCHPATH"])
        subprocess.run([os.environ["TORCHPY"],"-Bu",str(PC/"verify25.py"),str(work),
                        str(manifest),pkg["session"]],env=env,cwd=V,check=True)
    r,init,p=(rd(work/n) for n in ("result.json","initial.json","verified.json"))
    score=p["scored"]
    spec=pkg["jobs"][k]
    ex=spec["ex"]
    exp=pkg["experiment"]
    assert spec==r["spec"]==start["spec"]
    assert r["supervised_times"]==8000*{"E09":12,"E08":16}[ex]
    assert r["updates"]==r["samples"]==8000 and r["machine"]=="RTX3060"
    assert p["result"]==sha(work/"result.json") and p["config"]==sha(work/"run.json")
    assert r["fields_sha256"]==sha(work/"fields.pt") and r["checkpoint_sha256"]==sha(work/"checkpoint.pt")
    assert init["scale"]==(exp["scale"] if exp["arm"]=="rms" else 1.)
    assert all(init[n]==exp[n] for n in ("arm","order","data"))
    assert init["seed"]==spec["seed"] and k==key(spec["model"],ex,spec["seed"],init["arm"])
    ids=[v["id"] for v in r["validation"]]
    assert ids==pkg["examples"][ex]["val"]
    assert all(abs(score[n]-v)<1e-7 for n,v in baselines(ex,ids).items())
    duration=r["ended"]-r["started"]
    assert 0<duration<2700
    row=dict(**spec,run_id=r["run_id"],session=pkg["session"],config=p["config"],
             proof=sha(work/"verified.json"),cases=",".join(ids),wall_s=duration,
             supervised_times=r["supervised_times"],**{n:v for n,v in init.items() if n!="seed"},
             **{n:score[n] for n in SCORES})
    stamp(work/"receipt.json",row)
    return row


def ensure():
    protocol()
    info=verify()
    dry=rd(D/"dry.json")
    assert dry["source"]==sha(HERE/"dry37.py") and dry["config"]==sha(D/"prepared.json")
    assert set(dry["checks"])==set(info["tasks"])
    q=rd(BOOK)
    assert q["output37"]["rule"]==PIN and q["output37"]["ids"]==rd(D/"hold.json")["ids"]
    assert sha(PLAN)==rd(D/"hold.json")["plan"]
    assert q["continuous26"]["slots"]==1 and not q["continuous26"]["failure"]["block"]
    assert signed()["operator_stop"] and not any((d/"STOP").exists() for d in (D,V/"out/review36"))
    return q


def guard():
    q=ensure()
    mark=rd(PROOF)
    for p,h in mark["files"].items():
        assert sha(V/p)==h,p
    return q


def prepare():
    ensure()
    assert rd(V/"out/review36/release.json")["complete"]
    files=[D/"prepared.json",D/"hold.json",D/"dry.json",V/"out/review36/decision.json",
           V/"out/review36/release.json",V/"tools/review36/lane36.py",
           *(HERE/p for p in ("cycles37.py","policy37.py","compare37.py","rollout37.py",
                              "hold37.py","unit37.py","build37.py","dry37.py","targets37.py"))]
    mark=dict(rule=PIN,owner="pc",keys=[key(*t) for t in TASKS],
              files={str(p.relative_to(V)):sha(p) for p in files})
    if not PROOF.exists():
        dump(PROOF,dict(**mark,at=now(),source=commit()))
    assert all(rd(PROOF)[k]==v for k,v in mark.items())
    guard()


def run(task):
    k=key(*task)
    model=task[0]
    def preflight(_=None):
        q=guard()
        assert q["model_hold"][model]["reason"]==REASON
        ref,_=reference(model,task[1])
        work=GPU/k
        m=rd(work/"manifest.json")
        assert m["experiment"]["reference"]==ref and m["pc_owner"]==k
        assert k not in q["jobs"] and not (W/k).exists()
        assert sha(work/"manifest.json")==rd(D/"prepared.json")["tasks"][k]
        assert (D/"lease.json").exists() and rd(D/"lease.json")["tasks"].count(k)==1
    lane.GPU,lane.D,lane.remote,lane.collect=GPU,D,remote,collect
    lane.preflight=lane.check_gate=preflight
    preflight()
    if not (GPU/k/"authorized.json").exists():
        info=json.loads(subprocess.check_output(remote("status",k),timeout=45))
        assert not info["stop"] and not info["exists"] and not info["clock"]
    dump(D/"active.json",dict(key=k,at=now(),lease=sha(D/"lease.json")))
    row=lane.execute(k,task[2])
    print(now(),k,*(row[n] for n in SCORES),flush=True)
    results=records(model)
    table(D/(model+".csv"),results)
    if len(results)==8:
        v=verdict(model,results)
        stamp(D/(model+".decision.json"),dict(**v,table=sha(D/(model+".csv")),rule=PIN,
              receipts={r["id"]:r["proof"] for r in results}))
        print(now(),v,flush=True)


def records(model):
    result=[anchor(model,e) for m,e in sorted(REUSE) if m==model]
    for task in TASKS:
        if task[0]!=model:
            continue
        w=GPU/key(*task)
        if (w/"receipt.json").exists():
            result.append(collect(w.name))
    return result


def check_decision(model):
    record=rd(D/(model+".decision.json"))
    assert record["rule"]==PIN and record["table"]==sha(D/(model+".csv"))
    data=records(model)
    assert record["receipts"]=={r["id"]:r["proof"] for r in data}
    for k,v in verdict(model,data).items():
        assert record[k]==v
    return record["decision"]


def settle(model):
    """Release the unmodified book only for a fully replicated non-adoption."""
    path=D/(model+".decision.json")
    decision=check_decision(model)
    with locked() as q:
        audit=q["output37"].setdefault("decisions",{})
        if model in audit:
            assert audit[model]["proof"]==sha(path)
            return
        assert q["model_hold"][model]["reason"]==REASON
        assert all(q["jobs"][k]["stage"]=="reserved" for k in q["output37"]["ids"][model])
        audit[model]=dict(proof=sha(path),decision=decision,at=now())
        if decision=="retain":
            del q["model_hold"][model]
            q["held"]=sorted(set(q["held"])-{model})
        else:
            q["model_hold"][model].update(reason="replace_with_rms37",at=now())
