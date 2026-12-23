"""Adopt a one-shot change only in its 12 dynamic slots. Keep original receipts and static jobs."""

from contextlib import contextmanager
from copy import deepcopy
from context import V, rd, dump, sha, now, commit
from revision36 import (BOOK, PLAN, APP, UNITS, ROOT, SIGN, validate, metadata, active,
                        stamp, signed, PIN as PRIOR_RULE, sync)
from lane36 import clone
from lane25 import locked
from guard34 import mutex
from policy37 import D, PIN, RATES
from compare37 import check_decision, guard
from build36 import once
from build37 import HERE

ORDER=("E08","E09","E07","E10","E02","E03","E01","E04","E05","E06","01","02")


def replace_plan(app, model, units):
    assert model in RATES
    new=deepcopy(app)
    assert app["jobs"]==app["selection29"]["jobs"]
    links={}
    for k,s in app["jobs"].items():
        if s["model"]==model and s["track"] in ("p1_dynamic","p2_collision"):
            assert s["ex"] in ORDER and s["rate"]==RATES[model]
            assert (s["seed"],s["updates"],s["batch"])==(41,8000,1)
            links[k]="rms37-"+k
    plan={links.get(k,k):dict(s,id=links.get(k,k)) for k,s in app["jobs"].items()}
    assert len(links)==12 and len(plan)==102
    new["jobs"]=plan
    method=new["selection29"]
    method["jobs"]=plan
    method["scaled"]=[links.get(k,k) for k in method["scaled"]]
    assert set(links.values())<=set(method["scaled"])
    for k in links.values():
        s=plan[k]
        ex=s["ex"]
        profile=units[ex]
        meta=metadata(ex)
        assert profile["train_ids"]==meta["train"] and profile["data"]==meta["files"][ex+".pt"]
        assert active(s,method,meta) and not profile["solid"]
    new["output_units37"]={ex:units[ex] for ex in ORDER}
    return new,links


def assets():
    for n in ("batch29.py","station29.py"):
        assert sha(ROOT/n)==rd(SIGN)["assets"][n]
    line="    bind(trial,spec,package,meta)"
    code=once((ROOT/"batch29.py").read_text(),line,line+"""
    from unit37 import install
    assert spec["id"].startswith("rms37-") and spec["track"] in ("p1_dynamic","p2_collision")
    pr=package["output_units37"][spec["ex"]]
    assert pr["train_ids"]==meta["train"] and pr["data"]==meta["files"][spec["ex"]+".pt"]
    install(trial.model,pr["scale"])""")
    station=once((ROOT/"station29.py").read_text(),"import batch29 as worker","import batch37 as worker")
    station=once(station,'launcher=app["selection29"]["code"]','launcher=app["revision37"]["code"]')
    assert sha(HERE/"unit37.py")==rd(D/"prepared.json")["assets"]["unit37.py"]
    return {"batch37.py":code,"station37.py":station,"unit37.py":(HERE/"unit37.py").read_text()}


def replacement(book, mapping, sub):
    assert set(mapping.values())==set(sub["jobs"])
    assert not set(mapping.values())&set(book["jobs"])
    targets=deepcopy(book)
    for k,n in mapping.items():
        old=targets["jobs"].pop(k)
        new=sub["jobs"][n]
        assert old["spec"]==dict(new["spec"],id=k)
        targets["jobs"][n]=new
    targets["model_hold"].update(sub["model_hold"])
    return targets


def fresh(app,links):
    return dict(jobs={n:dict(owner="pc",stage="reserved",spec=app["jobs"][n],previous=k)
                      for k,n in links.items()},held=[],model_hold={},
                continuous26=dict(slots=1,wave=None,completed=[],
                                  failure=dict(count=0,cause=None,block=False)))


def choose(q,jobs,held,slots):
    assert slots==1
    if held:return None,[]
    for ex in ORDER:
        k,=[k for k,v in jobs.items() if v["spec"]["ex"]==ex]
        stage=jobs[k]["stage"]
        if stage=="verified":continue
        if stage=="reserved":return "measure",[k]
        assert stage in ("parked","profiled")
        return "continue",[k]
    return None,[]


class Revision:
    def __init__(self,model):
        self.model=model
        self.base=D/("main-"+model)
        self.sign=self.base/"signed.json"
        self.book=self.base/"owners.json"
        self.map=self.base/"map.json"
        self.app=self.base/"application.json"
        self.plan=self.base/"roster.json"
        self.decision=D/(model+".decision.json")

    def enable(self,r):
        assert check_decision(self.model)=="adopt"
        q=guard()
        proof=sha(self.decision)
        assert q["output37"]["decisions"][self.model]["proof"]==proof
        if not self.sign.exists():
            assert q["model_hold"][self.model]["reason"]=="replace_with_rms37"
            app,links=replace_plan(rd(APP),self.model,rd(UNITS))
            original={k:q["jobs"][k] for k in links}
            for k,j in original.items():
                assert j["owner"]=="pc"
                if j["stage"]=="verified":
                    assert sha(V/"out/review21"/k/"verified.json")==j["score"]["verified"]
                else:
                    assert j["stage"]=="reserved" and not j.get("run_id")
            for n in ("claims","waves","runs"):
                (self.base/n).mkdir(parents=True,exist_ok=True)
            paths=[]
            for n,text in assets().items():
                compile(text,n,"exec")
                f=self.base/n
                if not f.exists():f.write_text(text)
                assert f.read_text()==text
                paths.append(f)
            refs=sync(paths)
            alias=self.base/"station26.py"
            if not alias.exists():alias.write_bytes((self.base/"station37.py").read_bytes())
            install=dict(code=commit(),files={**rd(ROOT/"installed.json")["files"],**refs})
            app["files"].update(refs)
            app["revision37"]=dict(code=commit(),decision=proof,rule=PIN,units=sha(UNITS))
            stamp(self.base/"installed.json",install)
            stamp(self.map,links)
            stamp(self.plan,app["jobs"])
            stamp(self.app,app)
            stamp(self.base/"original.json",original)
            stamp(self.book,fresh(app,links))
            validate(replacement(q,links,rd(self.book)),app["jobs"])
            names=["map.json","roster.json","application.json","original.json","installed.json",
                   "station26.py",*refs]
            stamp(self.sign,dict(proof=proof,files={n:sha(self.base/n) for n in names},code=commit()))
        with locked() as book:
            state=book["output37"]["decisions"][self.model]
            if not state.get("revision"):
                assert book["model_hold"][self.model]["reason"]=="replace_with_rms37"
                for k,old in rd(self.base/"original.json").items():
                    assert book["jobs"][k]==old
                    if old["stage"]=="reserved":
                        book["jobs"][k].update(stage="diagnose",reason="superseded_by_rms37")
                del book["model_hold"][self.model]
                book["held"]=sorted(set(book["held"])-{self.model})
                state.update(revision=sha(self.sign),at_effective=now())
                validate(book,rd(PLAN))
        self.safe()
        self.connect(r)

    def safe(self):
        parent=guard()
        assert sha(self.sign)==parent["output37"]["decisions"][self.model]["revision"]
        proof=rd(self.sign)
        assert sha(self.decision)==proof["proof"] and rd(self.decision)["decision"]=="adopt"
        assert all(sha(self.base/n)==h for n,h in proof["files"].items())
        assert not (self.base/"STOP").exists()
        for k in rd(self.map):
            old=parent["jobs"][k]
            assert old["stage"] in ("verified","diagnose")
        sub=rd(self.book)
        assert not sub["continuous26"]["failure"]["block"]
        validate(replacement(parent,rd(self.map),sub),rd(self.plan))

    def subset(self,book,plan):
        jobs=book["jobs"]
        assert len(jobs)==12 and set(jobs)==set(rd(self.map).values())
        for k,v in jobs.items():
            assert v["owner"]=="pc" and v["spec"]==plan[k] and v["spec"]["model"]==self.model
        return jobs

    @contextmanager
    def own(self):
        with mutex(self.base/"lock"):
            q=rd(self.book)
            yield q
            self.subset(q,rd(self.plan))
            dump(self.book,q)

    def connect(self,r):
        ledger=self.ledger=clone("ledger26")
        worker=self.worker=clone("continuous26")
        for module in (ledger,worker):
            module.ROOT=self.base
            module.WAVES=self.base/"waves"
            module.CLAIMS=self.base/"claims"
            module.LEDGER=self.book
            module.safe=self.safe
            module.locked=self.own
        ledger.NEW=self.app
        ledger.HERE=self.base
        ledger.PLAN=self.plan
        ledger.cases=metadata
        ledger.validate=self.subset
        ledger.held_now=lambda q,j,b:set(q["model_hold"])
        ledger.next_work=choose
        worker.CURRENT=self.base/"current.json"
        worker.ENTRY=r.sequence.ENTRY.replace("station29.py","station37.py")
        assert "station37.py" in worker.ENTRY
        for n in ("files","check_wave","wave_path","rescore","close_wave","claim"):
            setattr(worker,n,getattr(ledger,n))

    def ready(self):
        self.safe()
        q=rd(self.book)
        return not q["model_hold"] and any(j["stage"]!="verified" for j in q["jobs"].values())

    def one(self,owner,wave):
        self.safe()
        dump(self.base/"lease.json",dict(at=now(),previous=owner,wave=wave,contract=sha(self.sign)))
        while True:
            token=self.ledger.claim()
            assert token
            k,=self.ledger.check_wave(token)["claims"]
            terminal=self.worker.monitor(token)
            result=self.worker.finalize(token,terminal)
            assert not result["failure"]["block"]
            row=rd(self.book)["jobs"][k]
            if row["stage"]=="profiled":continue
            assert row["stage"] in ("verified","investigate")
            dump(self.base/"returned.json",dict(at=now(),completed=k,stage=row["stage"]))
            return k
