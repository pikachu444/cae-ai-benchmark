"""Build only the specified 24k lite jobs with the existing train/validation data."""
from dataset import *
import base64,io,zipfile,re
CLOUD=BASE/'kaggle'
OWNER='pikachu444'
PIN='189b14efd3822ddd01d384b9c440fa3c7be6231bc8dad6aa71add8c6e520cc44'
def allowed():
    # Late jobs stay available to Windows right until a batch is reserved.
    return [(m,x,y) for m in ['5M','29M'] for x,y in [('E08','E04'),('E06','E09'),('E8','E9'),('01','02')]]+[('5M','09',None),('29M','09',None)]
def choose(pair):
    m,x,y=pair
    assert pair in allowed() and sha(BASE/'queue.json')==PIN
    lookup={j['id']:j for j in jobs()}
    return [lookup['long42-lite-'+m+'-'+ex+'-24k'] for ex in (x,y) if ex]
def worker():
    src=(HERE/'entry.py').read_text(encoding='utf8')
    def part(a,b):return src[src.index(a):src.index(b,src.index(a))]
    body='    torch.set_num_threads(1)\n'+part('    import runner16','    journal = work')
    body=body.replace('ROOT / "cases"','cases')
    body+=part('    def score(ids','        if step < N and step % 400')+part('    assert step == trial.samples','\ndef start(')
    body=body.replace('worker.COMMIT','app["commit"]')
    code=(HERE/'t4_worker.py').read_text(encoding='utf8').replace('    # ENTRY_CORE',body)
    compile(code,'t4_worker.py','exec')
    return code.encode()
BOOT=r'''# Two independent single-device 24k trials, scheduled on separate T4s when available.
import io,zipfile,base64,hashlib,tempfile,os,sys,subprocess
from pathlib import Path
archive=base64.b64decode("PAYLOAD")
assert hashlib.sha256(archive).hexdigest()=="SHA256"
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:z.extractall(root)
    n=int(subprocess.check_output([sys.executable,"-c","import torch; print(torch.cuda.device_count())"],text=True).strip().splitlines()[-1])
    assert n>=1
    print("LONG42 devices",n,flush=True)
    procs=[]
    for slot in range(NUMBER):
        if slot>=n:procs[slot-n].wait()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(slot%n),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        procs.append(subprocess.Popen([sys.executable,"-Bu",str(root/"t4_worker.py"),str(slot)],env=env))
    codes=[p.wait() for p in procs]
    print("LONG42 exit",codes,flush=True)
    if any(codes):raise RuntimeError("worker error")
'''
def build(batch):
    assert 1<=len(batch)<=2 and len({j['ex'] for j in batch})==len(batch)
    slug='cae-long42-'+'-'.join(j['ex'].lower() for j in batch)+'-'+batch[0]['model'].split('-')[-1].lower()
    files={'t4_worker.py':worker()}
    targets=[];datasets={}
    for slot,j in enumerate(batch):
        assert j['id'] not in old and j['model'] in ['lite-5M','lite-29M']
        d=scope(j); ex=j['ex']; key=j['id']; source=j['source']
        assert sha(d/'application.json')==j['manifest'] and sha(d/'plan.json')==j['plan']
        assert sha(HERE/'entry.py')==j['entry'] and sha(ROOT/'long39.py')==j['runner']
        a=read(d/'application.json');job=read(d/'plan.json')['jobs'][key]
        assert job==dict(id=key,spec=j['spec'],updates=24000)
        assert a['commit']==j['commit'] and a['jobs'][source]==j['spec']
        meta=a['examples'][ex]; method=a['selection29']
        assert meta['val']==j['val'] and len(meta['train'])==j['train_count']
        assert meta['group'] in ('dynamic','thermal','housing','side','beam','phone')
        datasets[meta['group']]=meta['data']
        pick=dict(decisions={j['model']:method['decisions'][j['model']]},jobs={source:method['jobs'][source]},
                  scaled=[source] if source in method['scaled'] else [],profiles={ex:method['profiles'][ex]} if source in method['scaled'] else {})
        app=dict(examples={ex:meta},jobs={source:j['spec']},commit=a['commit'],patience=a['patience'],selection29=pick)
        required={k:v for k,v in a['files'].items() if k.startswith('package/') or k in ('method29.py','injection29.py')}
        assert {'method29.py','injection29.py','package/src/runner16.py'}<=required.keys()
        for k,v in required.items():
            assert sha(ROOT/k)==v and (ROOT/k).resolve().is_relative_to(ROOT)
            b=(ROOT/k).read_bytes()
            assert files.setdefault(k,b)==b
        bundle=dict(app=app,plan={'jobs':{key:job}},digest=j['plan'],entry=j['entry'],manifest=j['manifest'],files=required,slug=slug)
        b=json.dumps(bundle,sort_keys=True,allow_nan=False).encode()
        files['spec%d.json'%slot]=b
        targets.append(dict(id=key,slot=slot,payload=hashlib.sha256(b).hexdigest()))
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for k,b in sorted(files.items()):
            assert not re.search(rb'(?i)(?:[a-z]:[\\/]users|/home/|BEGIN [A-Z ]*PRIVATE KEY|KGAT_[A-Za-z0-9_]+|https://[^ \n]*\?token=)',b),k
            z.writestr(zipfile.ZipInfo(k),b,compress_type=zipfile.ZIP_DEFLATED)
    blob=stream.getvalue()
    src=BOOT.replace('NUMBER',str(len(targets))).replace('SHA256',hashlib.sha256(blob).hexdigest()).replace('PAYLOAD',base64.b64encode(blob).decode())
    compile(src,'train.py','exec')
    assert len(src)<950000
    meta=dict(id=OWNER+'/'+slug,title=slug,code_file='train.py',language='python',kernel_type='script',
        is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,
        dataset_sources=sorted(OWNER+'/cae-'+g+'-v10' for g in datasets),competition_sources=[],kernel_sources=[],model_sources=[])
    return src.encode(),meta,dict(slug=slug,targets=targets,datasets=datasets,sha256=hashlib.sha256(src.encode()).hexdigest())
