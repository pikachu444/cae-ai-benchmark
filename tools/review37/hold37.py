"""Join the existing admission mutex. Never touch a signed book while review36 holds the device."""
import sys
from context import rd, now, sha, dump, commit
from revision36 import BOOK, PLAN, SIGN, validate, configure, signed
from policy37 import D, RATES, PIN, protocol
from lane25 import locked

REASON="review37_pending_output_scale"


def freeze(q, plan):
    jobs=validate(q,plan)
    if "output37" in q:
        assert q["output37"]["rule"]==PIN
        return False
    assert not (set(q["model_hold"])&set(RATES))
    frozen={}
    for m in RATES:
        selected = {k:v for k,v in jobs.items() if v["spec"]["model"]==m and v["owner"]=="pc"}
        waiting = [k for k,v in selected.items() if v["stage"]=="reserved"]
        assert waiting and all(not selected[k].get("run_id") for k in waiting)
        assert all(v["stage"] in ("verified","reserved") for v in selected.values())
        frozen[m]=sorted(waiting)
    at=now()
    q["output37"]=dict(rule=PIN,at=at,ids=frozen)
    for m,keys in frozen.items():
        q["model_hold"][m]=dict(id=keys[0],at=at,reason=REASON)
    q["held"]=sorted(set(q["held"])|set(frozen))
    validate(q,plan)
    return True


def install():
    protocol()
    configure()
    assert signed()["operator_stop"] and rd(SIGN)["roster"]==sha(PLAN)
    with locked() as q:
        protocol()
        if freeze(q,rd(PLAN)):
            assert not (D/"hold.json").exists()
            dump(D/"hold.json",dict(**q["output37"],commit=commit(),book_before=sha(BOOK),plan=sha(PLAN)))
    assert rd(BOOK)["output37"]["ids"]==rd(D/"hold.json")["ids"]
    print(now(),{k:len(v) for k,v in rd(D/"hold.json")["ids"].items()})


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--pending-only"]
    install()
