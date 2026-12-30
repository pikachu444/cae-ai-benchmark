"""Build, not submit, the private Kaggle kernel of the E07 stress and plastic-strain trial.

    python3 -B kernel42.py CODE_FOLDER      CODE_FOLDER holds stress42.py, train_stress42.py and code/

Training code, cases and start models are the ones of the 24,000-update runs, checked by hash.
"""
import base64, hashlib, io, json, os, sys, zipfile
from pathlib import Path

HERE = Path(os.environ['CAE_KAG42'])  # work folder beside the repository, with batches/ and ref/
USER = os.environ['KAGGLE_USER']
SLUG = 'cae-stress42-e07'; OUT = HERE/'batches'/SLUG; EX = 'E07'
RECEIVED = HERE/'batches/cae-long42-x1a/received'
HOURS = dict(transolver=.71, meshgraphnet=.92, geotransolver=1.1, figconvunet=.96, meshgraphnet_ar=1.34)  # 24,000 updates, measured on one T4
WEIGHTS = (.036, .054)
digest = lambda b: hashlib.sha256(b).hexdigest()

def plan(specs):
    """Name -> options. A: Crashtral weights. B: a tenth of them. C: both from scratch. D: other plastic-strain transform."""
    jobs = {}
    def add(arm, model, mode='continue', updates=8000, weights=WEIGHTS, scale=None):
        rate = specs[model]['rate']
        jobs[f'{arm}-{model}'] = dict(model=model, mode=mode, updates=updates, rate=rate if mode == 'joint' else rate/5,
            vm=weights[0], plastic=weights[1], eps_scale=scale, hours=HOURS[model]*updates/24000)
    for m in HOURS: add('A', m)
    for m in HOURS: add('B', m, weights=(WEIGHTS[0]/10, WEIGHTS[1]/10))
    for m in ('transolver', 'meshgraphnet'): add('D', m, scale=.05)
    for m in ('transolver', 'meshgraphnet'): add('C', m, mode='joint', updates=24000)
    return jobs

def lanes(jobs):
    out = [[], []]
    load = [0., 0.]
    for arm in 'ABDC':  # A first, so a cut session loses the least important runs
        for k in sorted((k for k in jobs if k[0] == arm), key=lambda k: -jobs[k]['hours']):
            i = load.index(min(load)); out[i].append(k); load[i] += jobs[k]['hours']
    return out, load

MAIN = r'''# E07 stress and plastic-strain trial. Two T4s, one run per GPU, no network, no test design.
import base64,hashlib,io,json,os,shutil,subprocess,sys,threading,time,zipfile
from pathlib import Path
began=time.time()
SMOKE=os.environ.get("STRESS42_SMOKE")
IN=Path(SMOKE or "/kaggle/input");WORK=Path.cwd();ROOT=Path(os.environ.get("STRESS42_ROOT","/tmp/stress42"));ROOT.mkdir(exist_ok=True)
sha=lambda p:hashlib.file_digest(open(p,"rb"),"sha256").hexdigest()
archive=base64.b64decode("@@PAYLOAD@@")
assert hashlib.sha256(archive).hexdigest()=="@@SHA@@"
with zipfile.ZipFile(io.BytesIO(archive)) as z:z.extractall(ROOT)
P=json.loads((ROOT/"plan.json").read_text())
os.environ.update(CUDA_MODULE_LOADING="LAZY",TORCH_COMPILE_DISABLE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PIP_NO_INDEX="1",WANDB_MODE="offline",HF_HUB_OFFLINE="1")
if not SMOKE:
    package,=IN.rglob("nemo8_runtime.bin")
    assert sha(package)==P["runtime"]
    with zipfile.ZipFile(package) as z:
        names=[n for n in z.namelist() if n.startswith("wheels/") and n.endswith(".whl")];z.extractall(ROOT,names)
    subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--no-cache-dir","--no-compile","--quiet",*[str(ROOT/n) for n in names]],check=True,timeout=1500)
    shutil.rmtree(ROOT/"wheels")
blob,=IN.rglob("cae9_lr.bin")
assert sha(blob)==P["blob"]
cases=ROOT/"cases";cases.mkdir()
with zipfile.ZipFile(blob) as z:
    for n,h in P["cases"].items():
        b=z.read(n);assert hashlib.sha256(b).hexdigest()==h,n
        (cases/n).write_bytes(b)
start={}
for m,h in P["start"].items():
    found=[p for p in IN.rglob("checkpoint.pt") if p.parent.name=="long42-%s-E07-24k"%m]
    assert len(found)==1 and sha(found[0])==h,m
    start[m]=found[0]
def run(gpu,names):
    for name in names:
        j=P["jobs"][name]
        if time.time()-began>P["limit_h"]*3600:
            print("NOT STARTED, no time:",name,flush=True);continue
        out=WORK/name;out.mkdir(exist_ok=True)
        args=["--application",str(ROOT/"app"/(j["model"]+".json")),"--id",j["id"],"--mode",j["mode"],"--updates",str(j["updates"]),"--rate",repr(j["rate"]),
            "--vm-weight",repr(j["vm"]),"--plastic-weight",repr(j["plastic"]),"--device","cpu" if SMOKE else "cuda","--out",str(out),"--cases",str(cases)]
        if j["mode"]=="continue":args+=["--checkpoint",str(start[j["model"]])]
        if j["eps_scale"]:args+=["--eps-scale",repr(j["eps_scale"])]
        t=time.time()
        with (out/"log.txt").open("w") as log:
            code=subprocess.run([sys.executable,"-Bu",str(ROOT/"train_stress42.py"),*args],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT).returncode
        for f in out.glob("state-*.pt"):f.unlink()
        print("STRESS42",name,"exit",code,round(time.time()-t),"s",(out/"log.txt").read_text()[-600:],flush=True)
threads=[threading.Thread(target=run,args=(i,names)) for i,names in enumerate(P["lanes"])]
[t.start() for t in threads];[t.join() for t in threads]
print("STRESS42 finished",sum((WORK/n/"result.json").exists() for n in P["jobs"]),"of",len(P["jobs"]),round((time.time()-began)/3600,2),"h",flush=True)
'''

def build(code):
    apps = {m: (OUT/'app'/(m+'.json')).read_bytes() for m in HOURS}; read = {m: json.loads(b) for m, b in apps.items()}
    specs, start, files = {}, {}, {}
    for m in HOURS:
        d = RECEIVED/f'long42-{m}-{EX}-24k'; r = json.loads((d/'result.json').read_text()); specs[m] = r['spec']
        assert r['updates'] == 24000 and r['spec'] == read[m]['jobs'][r['spec']['id']]
        start[m] = digest((d/'checkpoint.pt').read_bytes()); assert start[m] == r['checkpoint_sha256']
    metas = [a['examples'][EX] for a in read.values()]; assert all(x == metas[0] for x in metas); meta = metas[0]
    assert not set(meta['train']) & set(meta['val']) and set(meta['files']) == {EX+'.pt', *(v+'.pt' for v in meta['train']+meta['val'])}
    for m, a in read.items():
        small = dict(commit=a['commit'], examples={EX: meta}, jobs={specs[m]['id']: specs[m]}, selection29=a['selection29'])
        for k in ('target36', 'statistics38', 'output_units38'):
            if EX in a.get(k, {}): small[k] = {EX: a[k][EX]}
        files[f'app/{m}.json'] = json.dumps(small).encode()
        for k, h in a['files'].items():
            f = code/'code'/k
            if (k.startswith('package/') or k in ('method29.py', 'injection29.py', 'adapt19.py', 'lazy20.py', 'unit36.py', 'unit37.py', 'unit38.py')):
                assert digest(f.read_bytes()) == h, k
                files['code/'+k] = f.read_bytes()
    for k in ('stress42.py', 'train_stress42.py'): files[k] = (code/k).read_bytes()
    jobs = {k: dict(v, id=specs[v['model']]['id']) for k, v in plan(specs).items()}; order, load = lanes(jobs)
    files['plan.json'] = json.dumps(dict(jobs=jobs, lanes=order, start=start, blob=meta['data'], cases=meta['files'], limit_h=10,
        runtime=json.loads((HERE/'ref/extra/runtime-receipt.json').read_text())['sha256']), indent=1).encode()
    s = io.BytesIO()
    with zipfile.ZipFile(s, 'w', zipfile.ZIP_DEFLATED) as z:
        for k, b in sorted(files.items()):
            assert not any(w in b for w in (b'/home/', b'Users\\', b'KGAT_')), k
            z.writestr(zipfile.ZipInfo(k), b, compress_type=zipfile.ZIP_DEFLATED)
    src = MAIN.replace('@@SHA@@', digest(s.getvalue())).replace('@@PAYLOAD@@', base64.b64encode(s.getvalue()).decode()); compile(src, 'train.py', 'exec')
    assert len(src) < 950000
    (OUT/'kernel').mkdir(exist_ok=True); (OUT/'kernel/train.py').write_text(src)
    (OUT/'kernel/kernel-metadata.json').write_text(json.dumps(dict(id=USER+'/'+SLUG, title=SLUG, code_file='train.py', language='python', kernel_type='script',
        is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, dataset_sources=[USER+'/cae-p1-lr-train-val-v9', USER+'/cae-p1-t4-runtime-v8'],
        kernel_sources=[USER+'/cae-long42-x1a'], competition_sources=[], model_sources=[]), indent=1))
    print(len(src), [round(x, 2) for x in load]); [print(o) for o in order]
if __name__ == '__main__': build(Path(sys.argv[1]).resolve())
