"""Local 24k ledger. Only the approved 8k train/validation sets are used."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from statistics import mean
import hashlib, json, os, time, math, uuid
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent.parent
ROOT=Path.home()/'CAE-Oracle'/'review20'
BASE=ROOT/'long42'
PY=Path(os.environ['CAE_PYTHON'])
old={
'long39-lite-5M-E05-24k':'831d1d025dac7f8afca6966609d7aef69fb81987f253b60e6af4effae19c2fbe',
'long39-lite-5M-E01-24k':'871286d693e0fdcc44d301489176062383adc5ed6b770ed7fb0609eba85df339',
'long39-transolver-E01-24k':'f68ebd1cd05fdc7d33b57d692c905a00beadbdca679d614a34a1e1443872d7e1',
'long39-transolver-E05-24k':'92ca568047720cc72d21aca0edb12898d1caa086adf1edb15f3ec1aba31aa10e'}
KST=timezone(timedelta(hours=9))
def stamp(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t,KST).isoformat(timespec="seconds")
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def atomic(p,b):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.tmp')
    with t.open('xb') as fp:fp.write(b); fp.flush(); os.fsync(fp.fileno())
    for i in range(30):
        try:t.replace(p);return
        except PermissionError:
            if i==29:raise
            time.sleep(.3)
def dump(p,v):atomic(p,json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1).encode())
def scope(j):return ROOT/'long39' if j['id'] in old else BASE/j['ex']/j['model']
def folder(j):return scope(j)/j['id']
def within(x,y):return math.isclose(x,y,rel_tol=1.e-8,abs_tol=1.e-14)
def cloud_receipt(j):
    d=folder(j)
    entry=BASE/'verified'/(j['id']+'.json')
    if not entry.exists():return None
    slug=read(entry).get('slug')
    if not slug:return None
    assert Path(slug).name==slug and slug.startswith('cae-long42-')
    src=BASE/'kaggle'/slug
    info=read(src/'batch.json');state=read(src/'state.json')
    assert state['state'] in ('COMPLETE','VERIFIED') and state['private'] and state['version']==1
    assert info['slug']==slug and info['sha256']==sha(src/'train.py')
    target,=[item for item in info['targets'] if item['id']==j['id']]
    for name in ['run.json','result.json','fields.pt','checkpoint.pt']:
        assert sha(d/'kaggle'/name)==state['checks'][j['id']+'/'+name]
    return dict(target,slug=slug)
def verify(j,cloud=None):
    d=folder(j)
    if cloud is None and (d/'kaggle'/'result.json').is_file():cloud=cloud_receipt(j)
    if cloud is not None:
        assert j['id'] not in old and j['model'] in ['lite-5M','lite-29M']
        slug=cloud['slug']
        assert (d/'STOP').read_text().strip()=='Kaggle '+slug and not (d/'run.json').exists()
        assert not (d/'result.json').exists()
        d=d/'kaggle'
    file=d/'result.json'
    digest=sha(file)
    if j['id'] in old:assert digest==old[j['id']]
    r=read(file);cfg=read(d/'run.json');plan=read(scope(j)/'plan.json')
    appfile=scope(j)/'application.json'
    assert sha(appfile)==plan['application']
    app=read(appfile)
    assert cfg['plan']==sha(scope(j)/'plan.json') and plan['jobs'][j['id']]=={k:cfg[k] for k in ('id','spec','updates')}
    assert r['config_sha256']==sha(d/'run.json')
    assert r['id']==cfg['id']==j['id'] and r['commit']==app['commit']==j['commit']
    assert r['spec']==cfg['spec']==j['spec']==app['jobs'][j['source']]
    assert r['updates']==cfg['updates']==24000
    if cloud is None:assert r['machine']=='RTX3060'
    else:
        import random
        assert cfg['machine']==r['machine']=='Kaggle T4' and 'T4' in cfg['device']
        assert cfg['slug']==slug and cfg['entry']==j['entry'] and cfg['manifest']==j['manifest']
        assert cfg['started']==r['started']<r['ended']
        assert cfg['slot']==cloud['slot'] and cfg['payload']==cloud['payload']
        assert r['train_probe']==sorted(random.Random(39).sample(app['examples'][j['ex']]['train'],len(j['val'])))
        assert r['convergence'] in ('plateau_observed','no_plateau_at_N')
    assert [x['step'] for x in r['trace']]==list(range(200,24001,200))
    assert all(math.isfinite(x[f]) for x in r['trace'] for f in ['relative_pct','rmse_mm','objective','train_pct','train_mm'])
    meta=app['examples'][j['ex']]
    assert not set(meta['train']) & set(meta['val'])
    assert [v['id'] for v in r['validation']]==meta['val']==j['val']
    assert [v['id'] for v in r['train_validation']]==r['train_probe']
    assert len(r['train_probe'])==len(j['val']) and set(r['train_probe'])<=set(meta['train'])
    for v in r['validation']:
        assert within(v['rel_pct'],100*math.sqrt(v['sse_mm2']/v['ref_mm2']))
        assert within(v['rmse_mm'],math.sqrt(v['sse_mm2']/v['components']))
    for col,k in [('relative_pct','rel_pct'),('rmse_mm','rmse_mm')]:
        assert within(mean(v[k] for v in r['validation']),r[col]) and within(r['trace'][-1][col],r[col])
    for n in ('fields','checkpoint'):assert sha(d/(n+'.pt'))==r[n+'_sha256']
    summary={k:r[k] for k in ('id','relative_pct','rmse_mm','updates','convergence','best_step','seconds','validation_s','started','ended','fields_sha256','checkpoint_sha256')}
    if cloud is not None:summary.update(machine=r['machine'],slug=slug,slot=cfg['slot'])
    return dict(summary,source=j['source'],example=j['ex'],model=j['model'],result_sha256=digest,finished=stamp(r['ended']),reused=j['id'] in old)
def record(j,cloud=None):
    item=verify(j,cloud)
    target=BASE/'verified'/(j['id']+'.json')
    if target.exists():assert read(target)==item
    else:dump(target,item)
    return item
def jobs():
    q=read(BASE/'queue.json')
    assert len(q)==len(set(i['id'] for i in q))==len(set(i['source'] for i in q))==102
    assert len([i for i in q if i['id'] in old])==4
    return q
