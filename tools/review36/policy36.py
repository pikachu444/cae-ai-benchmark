"""Frozen development-only protocol for one output scale comparison."""
import math
from pathlib import Path
from statistics import mean
from context import V, rd, rows, sha
ROOT = V/'out/review36'
RULE = V/'docs/PROTOCOL36.md'
GEO='geotransolver'
SETS=('E09','E07')
LIMIT=10560
TASKS=[(ex,41,'rms') for ex in SETS]+[(ex,42,arm) for ex in SETS for arm in ('original','rms')]

def key(ex,seed,arm):
    assert (ex,seed,arm) in TASKS
    return f'geo36-{ex}-s{seed}-{arm}'

def eligible():
    p=ROOT/'E09'
    proof=rd(p/'done.json')
    assert all(sha(p/k)==v for k,v in proof['files'].items())
    train,val=(rows(p/(s+'.csv')) for s in ('train','val'))
    assert (len(train),len(val))==(116,14)
    assert not set(x['id'] for x in val)&set(x['id'] for x in train)
    def score(data):
        return mean(float(x['relative_pct']) for x in data)
    assert proof['delta']<.005 and score(train)>=.75*score(val)
    return dict(train=score(train),val=score(val),proof=sha(p/'done.json'))

def decide(entries):
    assert len(entries)==8
    lookup={(a['ex'],a['seed'],a['arm']):a for a in entries}
    pairs=[]
    for ex in SETS:
        for seed in (41,42):
            old,new=(lookup[ex,seed,arm] for arm in ('original','rms'))
            for k in ('ex','seed','updates','batch','rate','cases','order','zero','train_mean','matched_mean','data','model'):
                assert old[k]==new[k],k
            assert old['updates']==8000 and old['batch']==1 and old['rate']==5e-5 and old['model']==GEO
            assert seed==41 or old['initial']==new['initial']
            assert old['run_id']!=new['run_id']
            a,b=old['case_pct'],new['case_pct']
            assert math.isfinite(a+b) and a>0 and b>=0
            passed=b<=.95*a and (ex!='E09' or b<new['matched_mean'])
            pairs.append(dict(ex=ex,seed=seed,original=a,rms=b,gain=100*(1-b/a),passed=passed))
    return dict(decision='adopt' if all(p['passed'] for p in pairs) else 'retain',pairs=pairs)
