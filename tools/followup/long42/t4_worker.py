"""Private Kaggle worker. Built with the pinned child() core. No network or data export."""
import os, sys, hashlib, json, math, random, statistics, time, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=Path.cwd()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,d):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(d,allow_nan=False),encoding='utf8')
    t.replace(p)
def stage(inputroot,slot):
    bundle=read(ROOT/('spec%d.json'%slot))
    assert all(sha(ROOT/n)==h for n,h in bundle['files'].items())
    p,app=bundle['plan'],bundle['app']
    key,=p['jobs']
    spec=p['jobs'][key]['spec']
    meta=app['examples'][spec['ex']]
    assert set(meta['train']).isdisjoint(meta['val'])
    assert set(meta['files'])=={spec['ex']+'.pt'}|{v+'.pt' for v in meta['train']+meta['val']}
    blob,=inputroot.rglob('cae10_'+meta['group']+'.bin')
    assert sha(blob)==meta['data']
    dest=ROOT/('cases%d'%slot)
    dest.mkdir()
    with zipfile.ZipFile(blob) as archive:
        for n,digest in meta['files'].items():
            assert Path(n).name==n
            b=archive.read(n)
            assert hashlib.sha256(b).hexdigest()==digest
            (dest/n).write_bytes(b)
    return bundle,p,app,key,spec,dest
def run(slot):
    bundle,p,app,key,spec,cases=stage(Path('/kaggle/input'),slot)
    sys.path[:0]=[str(ROOT/'package/src'),str(ROOT)]
    import torch
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name()
    PC='Kaggle T4'
    work=OUT/key
    work.mkdir()
    write(work/'run.json',dict(p['jobs'][key],plan=bundle['digest'],started=time.time(),
        machine=PC,slug=bundle['slug'],slot=slot,device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
        manifest=bundle['manifest'],entry=bundle['entry'],payload=sha(ROOT/('spec%d.json'%slot))))
    config=sha(work/'run.json')
    N=p['jobs'][key]['updates']
    assert N==24000 and spec==app['jobs'][spec['id']] and spec['model'].startswith('lite-')
    def record(stage, **extra):
        if stage in ('ready','validated','complete'):
            print('LONG42',key,stage,step,flush=True)
    def reason():return None
    class Break(Exception):pass
    def guard():pass
    def leave():raise RuntimeError('worker interrupted')
    # ENTRY_CORE
if __name__=='__main__':
    assert __debug__
    sys.exit(run(int(sys.argv[1])))
