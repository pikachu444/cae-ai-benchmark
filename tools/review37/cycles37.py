"""One lock across the two review lanes. No task consumes another lane's receipt.

A standard parent job runs between groups. Geo has priority within each group,
followed by at most two comparisons. Newly trained pairs are kept adjacent.
"""
from contextlib import contextmanager
import sys, time, traceback
from context import V, rd, dump, sha, now, commit
import lane36 as geo
import compare37 as compare
from policy37 import D, PIN, TASKS, key, RATES
from revision36 import BOOK, SUB, MAIN, configure
from resolve36 import outcome, close
from guard34 import mutex
from rollout37 import Revision


def group(tasks, completed):
    remaining = [t for t in tasks if key(*t) not in completed]
    if not remaining:
        return []
    model, _, seed, _ = remaining[0]
    return [t for t in remaining if (t[0],t[2])==(model,seed)][:2]


def geo_ready(enrolled):
    if not enrolled:
        return False
    geo.guard()
    q = rd(SUB)
    return not q["model_hold"] and any(v["stage"]!="verified" for v in q["jobs"].values())


def close_decisions():
    for m in RATES:
        if (D/(m+".decision.json")).exists() and m not in rd(BOOK)["output37"].get("decisions",{}):
            compare.settle(m)


def cycle():
    # The old dispatcher has sole control until it closes the previous comparison.
    while not (geo.D/"release.json").exists() or not (D/"hold.json").exists():
        if any((d/n).exists() for d,n in [(geo.D,"issue.json"),(D,"STOP"),(geo.D,"STOP")]):
            raise RuntimeError("prior comparison or admission gate stopped")
        time.sleep(2)
    assert rd(geo.D/"release.json")["complete"]
    decision=outcome()
    enrolled=decision["decision"]=="adopt"
    r=configure()
    compare.prepare()
    if enrolled:
        geo.enable()
        ledger,worker=geo.isolated(r)
    else:
        close()
    print(now(),"36",decision["decision"],flush=True)
    close_decisions()
    adopted={}
    turn=0
    while True:
        compare.guard()
        for m,mark in rd(BOOK)["output37"].get("decisions",{}).items():
            if mark["decision"]=="adopt" and m not in adopted:
                revision=Revision(m)
                revision.enable(r)
                adopted[m]=revision
        available=(["geotransolver"] if geo_ready(enrolled) else []) + [
            m for m,revision in adopted.items() if revision.ready()]
        chosen=available[turn%len(available)] if available else None
        received={f.parent.name for f in compare.GPU.glob("*/receipt.json")}
        current=group(TASKS,received)
        if not chosen and not current:
            break
        with contextmanager(geo.ahead)(r,compare.guard) as (owner,wave):
            if chosen=="geotransolver":
                # This callback never starts a second job after a failed admission.
                k=geo.one(ledger,worker,owner,wave)
                assert rd(MAIN/"returned.json")["completed"]==k
                print(now(),"36 returned",k,flush=True)
            elif chosen:
                k=adopted[chosen].one(owner,wave)
                print(now(),"37 returned",k,flush=True)
            turn+=1
            if current:
                lease=dict(at=now(),previous=owner,wave=wave,admission=sha(compare.PROOF),
                           tasks=[key(*t) for t in current])
                dump(D/"lease.json",lease)
                for t in current:
                    compare.run(t)
                dump(D/"returned.json",dict(at=now(),lease=sha(D/"lease.json"),tasks=lease["tasks"]))
        # Parent can acknowledge the last main and launch its successor.
        close_decisions()
        time.sleep(3)
    if enrolled:
        dump(MAIN/"closure.json",dict(at=now(),proof=sha(SUB),held=rd(SUB)["model_hold"]))
    assert len(received)==len(TASKS)
    dump(D/"closure.json",dict(at=now(),decisions=rd(BOOK)["output37"]["decisions"],
                              source=commit(),rule=PIN))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--after-36"]
    with mutex(geo.D/"revision.lock"),mutex(D/"cycles.lock"):
        try:
            cycle()
        except Exception:
            dump(D/("issue-"+str(time.time_ns())+".json"),
                 dict(at=now(),trace=traceback.format_exc(),code=commit()))
            raise
