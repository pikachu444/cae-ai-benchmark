"""Borrow one device between work items without restarting the ongoing dispatcher.

When the preceding worker has exited and its artifacts have arrived, serialize
the comparison under the same Oracle admission lock. The dispatcher retains
the right to close that item and select its successor on lock release.
"""
import time,sys,subprocess,os,json,traceback
from context import V,rd,dump,sha,table,now,commit
from build36 import assert_assets,GPU,remote,source,PIN
from policy36 import eligible,decide,TASKS,SETS,key,ROOT as D,GEO
from continue34 import configure, signed, ROOT, PC
from guard34 import mutex
from pair25 import baselines
import series27 as lane

PREV='r16-p1_dynamic-lite-29M-E09-s41'
HOLD='r16-p1_dynamic-geotransolver-E09-s41'
BOOK=PC/'owners.json'
PROOF=D/'lease.json'
W=V/'out/review21'

def validate_slot(q, predecessor):
    current=q['continuous26']
    assert current['slots']==1 and not current['failure']['block']
    assert q['model_hold'][GEO]['id']==HOLD
    assert q['jobs'][HOLD]['stage']=='investigate'
    assert current['wave']==predecessor['wave']
    assert set(predecessor['states'])=={PREV}
    assert predecessor['known'] and not predecessor['active']
    assert predecessor['terminal']['results'][PREV]['stage']=='complete'
    assert q['jobs'][PREV]['stage']=='training' and 'remote_holds' in q['jobs'][PREV]
    assert q['jobs'][PREV]['run_id']==predecessor['states'][PREV]['job']['run_id']
    assert all(j['stage'] not in ('measuring','training') for k,j in q['jobs'].items() if k!=PREV)
    assert not any(key(*t) in q['jobs'] for t in TASKS)

def boundary():
    q=rd(BOOK)
    wave=q['continuous26']['wave']
    assert q['jobs'][PREV]['stage']=='training'
    while True:
        curr=rd(ROOT/'current.json')
        q=rd(BOOK)
        assert q['continuous26']['wave']==wave and not (D/'STOP').exists()
        if curr.get('terminal') and 'remote_holds' in q['jobs'][PREV]:
            validate_slot(q,curr)
            return wave
        time.sleep(.25 if curr.get('terminal') else 2)

def preflight(seed):
    assert seed in (41,42) and signed()['operator_stop']
    p=rd(PROOF)
    assert p['owner']=='pc' and p['protocol']==PIN and p['controller']==sha(__file__)
    assert sha(D/'prepared.json')==p['prepared']
    assert sha(D/'dry.json')==p['dry']
    assert sha(BOOK)==p['book'] and not (D/'STOP').exists()
    validate_slot(rd(BOOK),rd(ROOT/'current.json'))
    assert_assets()

def reference(ex):
    k,app=source(ex)
    s=rd(BOOK)['jobs'][k]['score']
    assert s['verified']==sha(W/k/'verified.json')
    path=GPU/key(ex,41,'rms')
    m=rd(path/'manifest.json')
    assert m['examples']==app['examples'] and m['selection29']==app['selection29']
    return dict(ex=ex,seed=41,arm='original',model=GEO,run_id=s['run_id'],rate=s['rate'],
        batch=s['batch'],updates=s['updates'],data=m['experiment']['data'],
        order=m['experiment']['order'],initial='seed41-procedure',
        cases=','.join(m['examples'][ex]['val']),proof=s['verified'],wall_s=s['wall_s'],
        **{a:s[a] for a in ('case_pct','case_mm','zero','train_mean','matched_mean')})

def collect(k):
    folder=GPU/k
    p=rd(folder/'manifest.json')
    start=rd(folder/'started.json')
    assert start['session']==p['session'] and start['manifest']==sha(folder/'manifest.json')
    if not (folder/'verified.json').exists():
        lane.fetch(k)
        assert rd(folder/'run.json')==start
        assert sha(PC/'verify25.py')==rd(PC/'setup.json')['verify']
        subprocess.run([os.environ['TORCHPY'],'-Bu',str(PC/'verify25.py'),str(folder),str(folder/'manifest.json'),p['session']],
          env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(V/'tools/review16')+':'+os.environ['TORCHPATH'],
          OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'),cwd=V,check=True)
    r=rd(folder/'result.json')
    init=rd(folder/'initial.json')
    proof=rd(folder/'verified.json')
    exp=p['experiment']
    s=proof['scored']
    spec=p['jobs'][k]
    ex=spec['ex']
    assert r['updates']==r['supervised_times']==r['samples']==8000 and spec==r['spec']
    assert r['machine']=='RTX3060' and proof['result']==sha(folder/'result.json')
    assert init['order']==exp['order'] and init['scale']==(exp['scale'] if exp['arm']=='rms' else 1.)
    ids=[entry['id'] for entry in r['validation']]
    assert ids==p['examples'][ex]['val']
    for name,v in baselines(ex,ids).items():
        assert abs(s[name]-v)<1e-7
    row=dict(**spec,run_id=r['run_id'],session=p['session'],wall_s=r['ended']-r['started'],
        cases=','.join(ids),config=proof['config'],proof=sha(folder/'verified.json'),
        **{k:v for k,v in init.items() if k!='seed'},
        **{a:s[a] for a in ('case_pct','case_mm','zero','train_mean','matched_mean')})
    dump(folder/'receipt.json',row)
    return row

def execute():
    lane.GPU,lane.D,lane.remote,lane.collect=GPU,D,remote,collect
    lane.preflight=preflight
    # check_gate originally checked pre-E08 reservations. Require the signed live roster here.
    lane.check_gate=lambda:preflight(41)
    log=[reference(ex) for ex in SETS]
    for t in TASKS:
        k=key(*t)
        dump(D/'active.json',dict(at=now(),key=k,session=rd(GPU/k/'manifest.json')['session']))
        v=lane.execute(k,t[1])
        log.append(v)
        table(D/'pairs.csv',log)
        print(now(),k,v['case_pct'],v['zero'],v['train_mean'],v['matched_mean'],flush=True)
    verdict=decide(log)
    clock=rd(D/'live.json')['clock']
    times=[rd(GPU/key(*t)/'result.json') for t in TASKS]
    assert all(a['ended']<=b['started'] for a,b in zip(times,times[1:]))
    assert times[-1]['ended']-clock['start']<10800
    dump(D/'decision.json',dict(at=now(),code=commit(),rule=PIN,table=sha(D/'pairs.csv'),
        span=times[-1]['ended']-clock['start'],**verdict))

def run():
    assert not PROOF.exists() and not (D/'decision.json').exists()
    assert_assets()
    r=configure()
    while not (D/'E09/done.json').is_file():
        assert not (D/'STOP').exists()
        time.sleep(4)
    stats=eligible()
    wave=boundary()
    with mutex(PC/'lock',True):
        q=rd(BOOK)
        previous=rd(ROOT/'current.json')
        validate_slot(q,previous)
        assert not r.sequence.inspect(wave)['active']
        receipt=ROOT/'claims'/PREV/'result.json'
        start=time.monotonic()
        while not receipt.is_file():
            assert time.monotonic()-start<180 and not (receipt.parent/'verification-error.json').exists()
            time.sleep(.5)
        assert rd(receipt)['verified']==sha(W/PREV/'verified.json')
        dump(PROOF,dict(wave=wave,acquired=now(),owner='pc',previous=PREV,protocol=PIN,
            controller=sha(__file__),code=commit(),evidence=stats,prepared=sha(D/'prepared.json'),
            dry=sha(D/'dry.json'),book=sha(BOOK),keys=[key(*t) for t in TASKS]))
        try:
            execute()
        finally:
            dump(D/'release.json',dict(at=now(),lease=sha(PROOF),complete=(D/'decision.json').is_file()))

if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--boundary']
    with mutex(D/'operator.lock'):
        try:
            run()
        except Exception:
            dump(D/'issue.json',dict(at=now(),trace=traceback.format_exc()))
            raise
