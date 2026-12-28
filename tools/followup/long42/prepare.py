from dataset import *
import sys,collections,shutil
sys.path.insert(0,str(ROOT))
import method29
from long39 import LOCKS,mutex
from contextlib import ExitStack
def pin(p,content):
    if not p.exists():atomic(p,content)
    assert p.read_bytes()==content,p
def encode(obj):return json.dumps(obj,indent=1,allow_nan=False).encode()
def adapter():
    assert sha(ROOT/'long39.py')=='bb6470f7213bce5e5078708e66779eab5b32cfef949731d6c9418894e01cfad4'
    s=(ROOT/'long39.py').read_text('utf8')
    def edit(a,b):
        nonlocal s
        assert s.count(a)==1
        s=s.replace(a,b)
    edit('import batch38 as worker','''from dataset import jobs, BASE, scope, folder, old, ROOT as NOTEBOOK
sys.path.insert(0,str(NOTEBOOK))
import batch38 as worker''')
    edit('OUT = ROOT / "long39"', '''active_job=next(j for j in jobs() if j["id"]==sys.argv[2])
assert active_job["id"] not in old
OUT=scope(active_job)
assert sha(OUT/"plan.json")==active_job["plan"] and sha(OUT/"application.json")==active_job["manifest"]
assert sha(Path(__file__))==active_job["entry"]
assert sha(ROOT/"long39.py")==active_job["runner"]''')
    edit('for p in (OUT, work)','for p in (BASE, ROOT, ROOT / "control26", OUT, work)')
    edit('    import runner16\n','''    import runner16
    if spec["model"]=="meshgraphnet_ar":
        import adapt19
        runner16.materialize=adapt19.factory(runner16.materialize)
''')
    edit('    # The only change of the training itself.', '''    if spec["model"]=="geotransolver":
        from unit36 import set_unit
        profile=app["target36"][spec["ex"]]
        assert spec["id"].startswith("rms36-")
        assert meta["files"][spec["ex"]+".pt"]==profile["data"]
        assert profile["train_ids"]==meta["train"]
        set_unit(trial.model.net,profile["scale"])
    # The only change of the training itself.''')
    # Directly runnable per-job transaction with the original long39 training loop and locks.
    compile(s,'entry.py','exec')
    pin(HERE/'entry.py',s.encode())
def main():
    assert __debug__ and PY.is_file()
    adapter()
    rows=read(HERE.parent/'verified.json')['rows']
    assert len(rows)==102 and len(set((x['example'],x['model']) for x in rows))==102
    found={p.parent.name for p in ROOT.glob('*/*/result.json') if read(p).get('updates')==24000}
    assert found==set(old),found
    by_ex={}; queue=[]; assets={}; inputs={}
    for x in rows:
        ex,name,src=x['example'],x['model'],x['job_id']
        baseline=ROOT/'main25'/src
        run=read(baseline/'run.json');b=read(baseline/'result.json')
        assert b['config_sha256']==sha(baseline/'run.json') and b['spec']==run['spec']==x['spec']
        assert b['relative_pct']==x['val_rel_l2_pct'] and b['rmse_mm']==x['val_rmse_mm']
        h=run['manifest']
        manifest,=list(ROOT.glob('approved*-'+str(uuid.UUID(h[:32]))+'.json'))
        assert sha(manifest)==h
        app=read(manifest);meta=app['examples'][ex]
        assert app['commit']==b['commit']==x['commit']
        spec=app['jobs'][src]
        assert spec==x['spec'] and spec['ex']==ex and spec['model']==name
        assert (spec['updates'],spec['seed'],spec['batch'])==(8000,41,1)
        assert [v['id'] for v in b['validation']]==meta['val']
        assert not set(meta['train']) & set(meta['val'])
        assert by_ex.setdefault(ex,meta)==meta
        method29.active(spec,app['selection29'],meta)
        if src.startswith(('eq38-','rms36-')):
            adj='target36' if name=='geotransolver' else 'statistics38' if name=='meshgraphnet_ar' else 'output_units38'
            profile=app[adj][ex]
            assert profile['train_ids']==meta['train'] and profile['data']==meta['files'][ex+'.pt']
        for cache,files in [(assets,app['files']),(inputs,meta['files'])]:
            for path,hashval in files.items():assert cache.setdefault(path,hashval)==hashval,path
        key=f'long39-{name}-{ex}-24k'
        reuse=key in old
        if not reuse:key=f'long42-{name}-{ex}-24k'
        budget=3*(x['seconds']+2*x['validation_s'])
        j=dict(id=key,source=src,spec=spec,commit=x['commit'],model=name,ex=ex,track=x['track'],
              val=meta['val'],train_count=len(meta['train']),manifest=h,seconds=budget,
              base_pct=x['val_rel_l2_pct'],base_mm=x['val_rmse_mm'],runner=sha(ROOT/'long39.py'),
              entry=sha(HERE/'entry.py'),limit=(.95 if name=='geotransolver' else .9) if ex=='09' else None)
        if reuse:
            previous=read(scope(j)/'application.json')
            assert previous['examples'][ex]==meta
            assert previous['selection29']['profiles'][ex]==app['selection29']['profiles'][ex]
            if name=='transolver':assert previous['output_units38'][ex]==app['output_units38'][ex]
            print('verified',key,record(j)['relative_pct'])
        else:
            plan=dict(application=h,runner=j['runner'],jobs={key:dict(id=key,spec=spec,updates=24000)})
            pin(scope(j)/'application.json',manifest.read_bytes())
            pin(scope(j)/'plan.json',encode(plan))
            j['plan']=sha(scope(j)/'plan.json')
        queue.append(j)
    assert len(by_ex['E02']['train'])==40 and len(by_ex['E05']['train'])==104
    print('scope',len(queue),len(assets),len(inputs),'total estimate hours',sum(j['seconds'] for j in queue if j['id'] not in old)/3600)
    for f,h in assets.items():assert sha(ROOT/f)==h,f
    for f,h in inputs.items():assert sha(ROOT/'cases'/f)==h,f
    order=['E01','E05','E02','E03','E04','E06','E07','E08','E09','E10','E8','E9','01','02','09']
    queue.sort(key=lambda j:(order.index(j['ex']),j['seconds']))
    assert len(queue)==102 and shutil.disk_usage(BASE).free>30*2**30
    with ExitStack() as held:
        for path in LOCKS:held.enter_context(mutex(path))
        pin(BASE/'queue.json',encode(queue))
        print('Ready',len(jobs()),[j['id'] for j in queue if j['id'] not in old][:5])
if __name__=='__main__':main()
