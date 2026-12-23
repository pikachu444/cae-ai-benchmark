"""Build a separate notebook worker from the signed single-slot launcher and trainer."""
import sys,uuid,json,subprocess
from context import now,rd,dump,sha,V,commit
from policy36 import TASKS, GEO, key, ROOT as D, LIMIT,RULE
from guard34 import PC
from freeze34 import ROOT, SIGN
from build27 import shell
from lane25 import SSH
from setup27 import NODE
from resume29 import sync

HERE=V/'tools/review36'
GPU=D/'gpu'
PIN='da538df73747d59c5ec371ceaeb61397f20920ea6cf5248ccab9cad6fc924e87'

def once(text,before,after):
    assert text.count(before)==1,before
    return text.replace(before,after)

def sources():
    source=ROOT/'serial29.py'
    assert sha(source)==rd(SIGN)['assets']['serial29.py']
    assert sha(PC/'verify25.py')==rd(PC/'setup.json')['verify']
    trainer=shell().replace('("main", 8000)','("comparison", 8000)')
    assert trainer.count('("comparison", 8000)')==1
    code=source.read_text().replace('approved25-','approved36-').replace('serial29.py','gpu36.py')
    code=once(code,'BASE = ROOT / "main25"','BASE = ROOT / "geo25"')
    code=once(code,'spec["seed"] == 41','spec["seed"] in (41,42)')
    code=once(code,'spec["role"] == "main"','spec["role"] == "comparison"')
    code=once(code,'launcher=package["selection29"]["code"]','launcher=package["launcher"]')
    a=code.index('    trial = runner16.materialize(')
    b=code.index('    step = 0',a)
    code=code[:a]+'''    from unit36 import initialize
    trial, checks = initialize(ROOT, package, spec, 'cuda')
    assert all(trial.meta[k] == meta[k] for k in ("train", "val"))
    if attempt:
        assert read(work/'initial.json') == checks
    else:
        atomic(work/'initial.json',checks)
''' +code[b:]
    code=once(code,'def stopped(work):','''CLOCK=BASE / "clock36.json"

def expired():
    if not CLOCK.exists():
        return False
    h=read(CLOCK)
    return time.time()>=h["until"] or time.monotonic()>=h["monotonic_until"]

def stopped(work):
    if expired() or (ROOT/'main25/STOP').exists():
        return True''')
    code=once(code,'        inputs(package, spec["ex"])','''        assert not stopped(work)
        if not CLOCK.exists():
            assert ident=="geo36-E09-s41-rms"
            atomic(CLOCK,dict(start=time.time(),until=time.time()+LIMIT_SECONDS,monotonic_until=time.monotonic()+LIMIT_SECONDS,rule=package["experiment"]["rule"]))
        assert read(CLOCK)["rule"]==package["experiment"]["rule"]
        inputs(package, spec["ex"])'''.replace('LIMIT_SECONDS',str(LIMIT)))
    code=once(code,'result = dict(free=available()', 'result = dict(clock=read(CLOCK) if CLOCK.exists() else None, free=available()')
    return {'gpu36.py':code,'shell36.py':trainer,'unit36.py':(HERE/'unit36.py').read_text()}

def source(ex):
    k=f'r16-p1_dynamic-geotransolver-{ex}-s41'
    m=ROOT/'claims'/k/'manifest.json'
    j=rd(PC/'owners.json')['jobs'][k]
    assert j['manifest']==sha(m)==rd(V/'out/review21'/k/'run.json')['manifest']
    ref=rd(m)
    assert ref['jobs'][k]==j['spec']
    return k,ref

def remote(action,k,*args):
    cfg=GPU/k/'manifest.json'
    return SSH+[' '.join([NODE.replace('gpu27.py','gpu36.py'),action,sha(cfg),k,*args])]

def assert_assets():
    p=rd(D/'prepared.json')
    assert p['rule']==PIN==sha(RULE) and p['contract']==sha(SIGN)
    for name,src in sources().items():
        assert sha(D/name)==p['files'][name] and (D/name).read_text()==src
    assert p['tasks']=={key(*t):sha(GPU/key(*t)/'manifest.json') for t in TASKS}
    return p

def prepare():
    assert sha(RULE)==PIN and not (D/'prepared.json').exists()
    paths=[]
    for name,src in sources().items():
        compile(src,name,'exec')
        path=D/name
        if not path.exists():path.write_text(src)
        assert path.read_text()==src
        paths.append(path)
    hashes={f.name:sha(f) for f in paths}
    jobs={}
    for ex,seed,arm in TASKS:
        old,base=source(ex)
        original=base['jobs'][old]
        stats=rd(D/'signal'/(ex+'.json'))
        assert stats['data']==base['examples'][ex]['files'][ex+'.pt']
        assert base['files']['package/src/shell16.py']==sha(V/'tools/review16/shell16.py')
        k=key(ex,seed,arm)
        spec=dict(original,seed=seed,id=k,role='comparison')
        exp=dict(arm=arm,reference=original,data=stats['data'],scale=stats['scale'],order=stats['order'][str(seed)],rule=PIN)
        path=GPU/k/'manifest.json'
        base.pop('run_id')
        session=rd(path)['session'] if path.exists() else str(uuid.uuid4())
        base.update(jobs={k:spec},session=session,pc_owner=k,launcher=commit(),experiment=exp)
        base['files'].update(hashes)
        if not path.exists():dump(path,base)
        assert rd(path)==base
        jobs[k]=sha(path)
        approved=D/('approved36-'+str(uuid.UUID(jobs[k][:32]))+'.json')
        if not approved.exists():approved.write_bytes(path.read_bytes())
        assert sha(approved)==jobs[k]
        paths.append(approved)
    sync(paths)
    for k in jobs:
        s=json.loads(subprocess.check_output(remote('status',k),timeout=45))
        assert not s['exists'] and not s['stop'] and not s['clock']
    dump(D/'prepared.json',dict(at=now(),files=hashes,tasks=jobs,contract=sha(SIGN),code=commit(),rule=PIN))
    assert_assets()

if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--prepare']
    prepare()
