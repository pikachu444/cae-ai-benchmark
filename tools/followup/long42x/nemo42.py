"""Kaggle payloads for the PhysicsNeMo models: the pinned core of entry.py, run on one T4 per process.

The training part is cut out of entry.py exactly as pack42.py does for the Crashtral sizes. Added:
the offline PhysicsNeMo wheels, lazy20.setup() and the environment of worker20.py.
"""
import base64, hashlib, io, json, re, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWNER = 'pikachu444'
MODELS = ('transolver', 'geotransolver', 'meshgraphnet', 'meshgraphnet_ar', 'figconvunet')
EXTRA = ('adapt19.py', 'lazy20.py', 'unit36.py', 'unit37.py', 'unit38.py')
ADJUST = ('target36', 'statistics38', 'output_units38')
# Group -> private dataset and its blob. pilots (E03, E07, E10) has its own name.
DATA = {g: (OWNER + '/cae-' + g + '-v10', 'cae10_' + g + '.bin') for g in ('dynamic', 'thermal', 'housing', 'side', 'beam', 'phone')}
DATA['pilots'] = (OWNER + '/cae-p1-lr-train-val-v9', 'cae9_lr.bin')
RUNTIME = OWNER + '/cae-p1-t4-runtime-v8'
digest = lambda b: hashlib.sha256(b).hexdigest()


def one(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


def worker(entry, t4):
    """entry.py and t4_worker.py as text -> worker source. The training statements stay as they are."""
    def part(a, b):
        return entry[entry.index(a):entry.index(b, entry.index(a))]

    setup = '    torch.set_num_threads(1)\n    import lazy20\n\n    lazy20.setup()\n' + part('    import runner16', '    journal = work')
    setup = setup.replace('ROOT / "cases"', 'cases')
    loop = part('    def score(ids', '        if step < N and step % 400') + part('    assert step == trial.samples', '\ndef start(')
    loop = loop.replace('worker.COMMIT', 'app["commit"]')
    code = one(t4, '    # ENTRY_CORE', setup + PROBE + loop)
    code = one(code, " and spec['model'].startswith('lite-')", " and spec['model'] in %r" % (MODELS,))
    code = one(code, "dest=ROOT/('cases%d'%slot)", "dest=ROOT/('cases%d-%d'%(slot,os.getpid()))")
    code = one(code, "inputroot.rglob('cae10_'+meta['group']+'.bin')", "inputroot.rglob(bundle['blob'])")
    code = one(code, 'def run(slot):', 'def run(slot,brief=None):')
    code = one(code, 'sys.exit(run(int(sys.argv[1])))', 'sys.exit(run(int(sys.argv[1]),json.loads(sys.argv[2]) if len(sys.argv)>2 else None))')
    compile(code, 'worker_nemo.py', 'exec')
    return code


# Only with a probe request: a few updates on the 24,000-update schedule, one scoring, no result file.
PROBE = '''    if brief:
        torch.cuda.reset_peak_memory_stats()
        times=[];values=[]
        for step in range(1,brief['updates']+1):
            t0=time.perf_counter();values.append(trial.update(step));torch.cuda.synchronize()
            times.append(time.perf_counter()-t0)
        warm=times[min(20,len(times)//2):]
        info=dict(id=key,case=brief['case'],updates=step,median_s=statistics.median(warm),mean_s=statistics.mean(warm),
            objective=statistics.mean(values),alloc_mib=torch.cuda.max_memory_allocated()/2**20)
        if brief['score']:
            t0=time.perf_counter();rows={}
            for name,ids in (('val',val),('train',sorted(random.Random(39).sample(train,len(val))))):
                trial.meta['val']=ids;rows[name]=runner16.evaluate(trial,lambda:None,config);trial.meta['val']=val
            info.update(score_s=time.perf_counter()-t0,relative_pct=statistics.mean(r['rel_pct'] for r in rows['val']),
                rmse_mm=statistics.mean(r['rmse_mm'] for r in rows['val']),train_pct=statistics.mean(r['rel_pct'] for r in rows['train']))
        info.update(peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print('PROBE '+json.dumps(info),flush=True)
        return 0
'''


def bundle(app, plan, key, files, slug, slot, entry_hash, manifest, plan_hash):
    """One run: reduced settings with every file hash, checked against the approved ones."""
    job = plan['jobs'][key]
    spec = job['spec']; ex, model, source = spec['ex'], spec['model'], spec['id']
    assert model in MODELS and job == dict(id=key, spec=spec, updates=24000) and app['jobs'][source] == spec
    assert (spec['updates'], spec['batch'], spec['seed']) == (8000, 1, 41)
    meta = app['examples'][ex]; method = app['selection29']
    assert set(meta['train']).isdisjoint(meta['val'])
    on = source in method['scaled']
    pick = dict(decisions={model: method['decisions'][model]}, jobs={source: method['jobs'][source]},
                scaled=[source] if on else [], profiles={ex: method['profiles'][ex]} if on else {})
    small = dict(examples={ex: meta}, jobs={source: spec}, commit=app['commit'], patience=app['patience'], selection29=pick)
    for k in ADJUST:
        if k in app and ex in app[k]:
            small[k] = {ex: app[k][ex]}
    need = {k: v for k, v in app['files'].items() if k.startswith('package/') or k in ('method29.py', 'injection29.py') + EXTRA}
    must = {'method29.py', 'injection29.py', 'lazy20.py', 'package/src/runner16.py'}
    if model == 'meshgraphnet_ar': must |= {'adapt19.py'}
    if source.startswith('eq38-'): must |= {'unit38.py', 'unit37.py'}
    if source.startswith('rms36-'): must |= {'unit36.py'}
    assert must <= need.keys(), must - need.keys()
    for k, v in need.items():
        assert digest(files[k]) == v, k
    return dict(app=small, plan={'jobs': {key: job}}, digest=plan_hash, entry=entry_hash, manifest=manifest, files=need, slug=slug, blob=DATA[meta['group']][1])


BOOT = r'''# Independent single-GPU runs on the two T4s of one private session. No network.
import io,zipfile,base64,hashlib,tempfile,os,sys,subprocess,json,time
from pathlib import Path
began=time.time()
archive=base64.b64decode("@@PAYLOAD@@")
assert hashlib.sha256(archive).hexdigest()=="@@SHA256@@"
RUNTIME=json.loads('@@OFFLINE@@')
os.environ.update(CUDA_MODULE_LOADING="LAZY",TORCH_COMPILE_DISABLE="1",OPENBLAS_NUM_THREADS="1",HF_HUB_OFFLINE="1",
    WANDB_MODE="offline",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",WANDB_DISABLED="true",PIP_NO_INDEX="1",PIP_DISABLE_PIP_VERSION_CHECK="1")
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    assert sys.version_info[:2]==(3,13)
    package,=Path("/kaggle/input").rglob("nemo8_runtime.bin")
    assert package.stat().st_size==RUNTIME["length"]
    with package.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==RUNTIME["sha256"]
    with zipfile.ZipFile(package) as z:
        names=[n for n in z.namelist() if n.startswith("wheels/") and n.endswith(".whl")]
        z.extractall(root,names)
    subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--no-cache-dir","--no-compile","--quiet",
        *[str(root/n) for n in names]],check=True,timeout=1500)
    for n in names:(root/n).unlink()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:z.extractall(root)
    print("LONG42 runtime",round(time.time()-began),"s cpu",os.cpu_count(),flush=True)
    print(subprocess.run(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout,flush=True)
    n=int(subprocess.check_output([sys.executable,"-c","import torch; print(torch.__version__,torch.version.cuda); print(torch.cuda.device_count())"],text=True).strip().splitlines()[-1])
    assert n>=1
    print("LONG42 devices",n,flush=True)
    def start(slot,gpu,*args):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        return subprocess.Popen([sys.executable,"-Bu",str(root/"worker_nemo.py"),str(slot),*args],env=env)
@@MAIN@@'''


def pack(files, runs, main, slug, groups, runtime):
    """files: name -> bytes. runs: bundles in slot order. Returns train.py and its metadata."""
    files = dict(files)
    for i, b in enumerate(runs):
        files['spec%d.json' % i] = json.dumps(b, sort_keys=True, allow_nan=False).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as z:
        for k, b in sorted(files.items()):
            assert not re.search(rb'(?i)(?:[a-z]:[\\/](?:users|sourcecodes)|/home/|BEGIN [A-Z ]*PRIVATE KEY|KGAT_[A-Za-z0-9_]+|tail[0-9a-f]+\.ts\.net|https://[^ \n]*\?token=)', b), k
            z.writestr(zipfile.ZipInfo(k), b, compress_type=zipfile.ZIP_DEFLATED)
    blob = stream.getvalue()
    src = BOOT.replace('@@MAIN@@', main).replace('@@OFFLINE@@', json.dumps({k: runtime[k] for k in ('sha256', 'length')}))
    src = src.replace('@@SHA256@@', digest(blob)).replace('@@PAYLOAD@@', base64.b64encode(blob).decode())
    compile(src, 'train.py', 'exec')
    assert len(src) < 950000 and re.fullmatch('cae-long42-[a-z0-9-]+', slug)
    meta = dict(id=OWNER + '/' + slug, title=slug, code_file='train.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                dataset_sources=sorted([RUNTIME] + [DATA[g][0] for g in groups]),
                competition_sources=[], kernel_sources=[], model_sources=[])
    return src.encode(), meta
