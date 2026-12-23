"""Measure telemetry coverage independently of the ML score, including gaps and clock changes."""
from datetime import datetime,timezone,timedelta
from statistics import median
from context import V,rd,sha,now,dump,rows,table,commit
from policy36 import ROOT as D,TASKS,key
from continue34 import ROOT, PC,PLAN
from forecast34 import envelope,speed
from power30 import classify,intervals,stream,ROOT as P

KST=timezone(timedelta(hours=9))
def local(t):
    return datetime.fromtimestamp(t,KST).isoformat(timespec='seconds')

def instrument():
    before=list(stream(PC/'device.jsonl'))
    after=list(stream(D/'power.jsonl'))
    assert before and after
    event=rd(P/'last_events.json')
    f=P/'power_events'/event['path']
    assert event['sha']==sha(f)
    periods=intervals(rd(f))
    measurements=before+after
    assert all(x['t']<=y['t'] for x,y in zip(measurements,measurements[1:]))
    out=[]
    q=rd(PC/'owners.json')
    for k in list(rd(PLAN))+[key(*t) for t in TASKS]:
        w=V/'out/review21'/k if k in q['jobs'] else D/'gpu'/k
        if not (w/'verified.json').is_file():continue
        j=rd(w/'result.json')
        assert rd(w/'verified.json')['result']==sha(w/'result.json')
        t0,t1=j['started'],j['ended']
        solo=rd(w/'run.json').get('solo',True)
        flags=classify(t0,t1,periods,measurements,solo,event['at']>=t1)
        out.append(dict(id=k,start=local(t0),end=local(t1),**flags))
    table(D/'timing.csv',out)
    info=dict(at=now(),old_end=local(before[-1]['t']),resumed=local(after[0]['t']),latest=local(after[-1]['t']),
        count=len(after),events=event,watts=median(float(x['power.draw']) for x in after),
        mhz=median(float(x['clocks.sm']) for x in after),
        above=sum(float(x['power.draw'])>56 for x in after),
        full=sum(a['time_comparable'] for a in out),total=len(out))
    dump(D/'coverage.json',info)
    return info

def eta():
    q=rd(PC/'owners.json')
    snap=rd(ROOT/'current.json')
    k,j=next(iter(snap['states'].items()))
    if q['jobs'][k]['stage']!='training':return
    e=envelope(rd(PLAN),q,snap['at'],rd(PC/'summary.json')['forecast']['per_update'],
        rd(V/'out/review22/mesh/sizes.json'),speed(),dict(key=k,state=j['state']),fe=0)
    e.update(code=commit(),step=j['state']['step'],job=k,source=sha(__file__))
    dump(D/'forecast.json',e)
    return e['counts'],e['conditional']

if __name__=='__main__':
    print(instrument())
    print(eta())
