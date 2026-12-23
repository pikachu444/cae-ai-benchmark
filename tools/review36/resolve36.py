"""Close a non-adoption decision once, without mutating a score or a pending specification."""
import sys
from context import rd,dump,sha,now,commit
from slot36 import D,W,BOOK,PROOF,GPU,HOLD,reference,signed,configure
from policy36 import decide,key,TASKS,SETS,GEO
from build36 import assert_assets,PIN
from continue34 import PLAN
from lane25 import locked,baseline
from routing26 import validate,held

def outcome():
    assert_assets()
    p=rd(D/'decision.json')
    assert p['table']==sha(D/'pairs.csv') and p['span']<10800 and p['rule']==PIN
    finished=rd(D/'release.json')
    assert finished['complete'] and finished['lease']==sha(PROOF)
    data=[reference(ex) for ex in SETS]
    for task in TASKS:
        work=GPU/key(*task)
        r=rd(work/'receipt.json')
        verify=rd(work/'verified.json')
        assert r['proof']==sha(work/'verified.json')
        assert verify['result']==sha(work/'result.json')
        assert r['config']==verify['config']==sha(work/'run.json')
        assert all(r[n]==verify['scored'][n] for n in ('case_pct','case_mm','zero','train_mean','matched_mean'))
        assert rd(work/'result.json')['fields_sha256']==sha(work/'fields.pt')
        data.append(r)
    result=decide(data)
    assert all(p[n]==result[n] for n in result)
    return p

def release(q,proof):
    job=q['jobs'][HOLD]
    if 'review36' in q:
        assert q['review36']['resolution']==proof and job['stage']=='verified'
        return False
    assert job['stage']=='investigate' and job['reason']=='above_matched_mean'
    alert=q['model_hold'][GEO]
    assert alert['id']==HOLD and alert['reason']==job['reason']
    assert q['geo27']['stage']=='retained'
    assert job['score']['case_pct']>job['score']['matched_mean']
    q['review36']=dict(resolution=proof,at=now(),prior=alert,decision='retain',reason='performance limitation')
    job.update(stage='verified',reason='reviewed_above_matched_mean',review36=proof)
    del q['model_hold'][GEO]
    return True

def close():
    configure()
    assert signed()['operator_stop'] and outcome()['decision']=='retain'
    dest=D/'resolution.json'
    with locked() as q:
        jobs=validate(q,rd(PLAN))
        j=jobs[HOLD]
        assert sha(W/HOLD/'verified.json')==j['score']['verified']
        if not dest.exists():
            assert 'review36' not in q
            dump(dest,dict(at=now(),code=commit(),decision=sha(D/'decision.json'),previous=j,
                alert=q['model_hold'][GEO],remaining=[k for k,v in jobs.items() if v['spec']['model']==GEO and v['stage']=='reserved']))
        assert rd(dest)['previous']['score']==j['score'] and rd(dest)['decision']==sha(D/'decision.json')
        if release(q,sha(dest)):
            q['held']=sorted(held(q,jobs,baseline()['matched_mean']))
            assert GEO not in q['held']
        validate(q,rd(PLAN))
    assert rd(BOOK)['review36']['resolution']==sha(dest)
    print(now(),rd(BOOK)['review36']['decision'],len(rd(dest)['remaining']))

if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--retain-after-review']
    close()
