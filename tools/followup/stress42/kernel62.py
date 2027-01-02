"""Build, not start, one batch of the 62 joint runs: displacement, von Mises stress and plastic strain from scratch.

    python3 -B kernel62.py CODE_FOLDER NAME kaggle|laptop EX:MODEL [EX:MODEL ...]

Method (fixed on 2 January 2027, before any test score was read): METHOD below, the same for every example and model.
The model settings are those of the finished 24,000-update displacement run of the same model and example.
"""
import base64, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import kernel42

KAG = Path(os.environ['CAE_KAG42']); USER = os.environ['KAGGLE_USER']
JOBS = Path(os.environ['CAE_JOBS'])    # lines "name run application cases example" of the 102 finished runs
TWO = Path(os.environ['CAE_STRESS2'])  # folder with app/ and cases/ of pack_stress42.py
METHOD = dict(mode='joint', updates=24000, vm=.036, plastic=.054, eps_scale=None)
SETS = {'5a40cc16': ('cae-p1-lr-train-val-v9', 'cae9_lr.bin'), '8f62b232': ('cae-dynamic-v10', 'cae10_dynamic.bin')}
PARTS = ('method29.py', 'injection29.py', 'adapt19.py', 'lazy20.py', 'unit36.py', 'unit37.py', 'unit38.py')
digest = lambda b: hashlib.sha256(b).hexdigest()

def sub(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

MAIN = sub(kernel42.MAIN, '# E07 stress and plastic-strain trial.', '# Joint training of displacement, stress and plastic strain.')
i, j = MAIN.index('blob,=IN.rglob'), MAIN.index('def run(gpu,names):')
MAIN = MAIN[:i] + '''cases=ROOT/"cases";cases.mkdir()
for s in P["sets"]:
    blob,=IN.rglob(s["file"])
    assert sha(blob)==s["sha256"]
    with zipfile.ZipFile(blob) as z:
        for n,h in s["cases"].items():
            b=z.read(n);assert hashlib.sha256(b).hexdigest()==h,n
            (cases/n).write_bytes(b)
print("STRESS42 data packages match",flush=True)
''' + MAIN[j:]
MAIN = sub(MAIN, 'str(ROOT/"app"/(j["model"]+".json"))', 'str(ROOT/"app"/(name+".json"))')
MAIN = sub(MAIN, '        if j["mode"]=="continue":args+=["--checkpoint",str(start[j["model"]])]\n', '')

def finished():
    out = {}
    for l in JOBS.read_text().split('\n'):
        if l.strip():
            n, run, app, _, ex = l.split(); r = json.loads((JOBS.parent/run/'result.json').read_text())
            out[ex+':'+r['spec']['model']] = (r, JOBS.parent/app)
    return out

def build(code, name, where, want):
    done = finished(); pinned = {}
    for _, p in done.values():  # the code of the finished runs; the same file must have one hash everywhere
        for k, h in json.loads(p.read_text())['files'].items():
            if k.startswith('package/') or k in PARTS: assert pinned.setdefault(k, h) == h, k
    files, jobs, sets, cases2 = {}, {}, {}, {}
    for key in want:
        ex, model = key.split(':'); run, path = done[key]; spec = run['spec']; assert run['updates'] == 24000
        study2 = ex in ('01', '02')
        if study2: path = TWO/'app'/((('transolver' if model.startswith('lite') else model))+'.json')
        a = json.loads(path.read_text()); assert a['jobs'][spec['id']] == spec, key
        meta = a['examples'][ex]; assert not set(meta['train']) & set(meta['val'])
        assert set(meta['files']) == {ex+'.pt', *(v+'.pt' for v in meta['train']+meta['val'])}
        small = dict(commit=a['commit'], examples={ex: meta}, jobs={spec['id']: spec}, selection29=a['selection29'])
        for k in ('target36', 'statistics38', 'output_units38'):
            if ex in a.get(k, {}): small[k] = {ex: a[k][ex]}
        job = 'C-'+ex+'-'+model; files[f'app/{job}.json'] = json.dumps(small).encode()
        jobs[job] = dict(METHOD, model=model, ex=ex, id=spec['id'], rate=None if model.startswith('lite') else spec['rate'],
                         hours=(run['seconds']+run.get('validation_s', 0))/3600)
        if study2: cases2.update(meta['files'])
        else:
            ref, file = SETS[meta['data'][:8]]; s = sets.setdefault(ref, dict(file=file, sha256=meta['data'], cases={})); s['cases'].update(meta['files'])
    for k, h in pinned.items():
        f = (code/'code'/k).read_bytes(); assert digest(f) == h, k
        files['code/'+k] = f
    for k in ('stress42.py', 'train_stress42.py'): files[k] = (code/k).read_bytes()
    lanes, load = [[], []], [0., 0.]
    # Examples in the order given, longest run first within each example.
    for k in sorted(jobs, key=lambda k: (list(dict.fromkeys(x.split(':')[0] for x in want)).index(jobs[k]['ex']), -jobs[k]['hours'])):
        n = load.index(min(load)) if where == 'kaggle' else 0
        lanes[n].append(k); load[n] += jobs[k]['hours']
    assert where == 'laptop' or not cases2, 'study 2 stress data stay off Kaggle'
    flat = {n: h for s in sets.values() for n, h in s['cases'].items()} | cases2
    plan = dict(jobs=jobs, lanes=lanes, start={}, cases=flat, sets=[dict(v, ref=k) for k, v in sets.items()], limit_h=10,
                runtime=json.loads((KAG/'ref/extra/runtime-receipt.json').read_text())['sha256'])
    files['plan.json'] = json.dumps(plan, indent=1).encode()
    s = io.BytesIO()
    with zipfile.ZipFile(s, 'w', zipfile.ZIP_DEFLATED) as z:
        for k, b in sorted(files.items()):
            assert not any(w in b for w in (b'/home/', b'Users\\', b'KGAT_')), k
            z.writestr(zipfile.ZipInfo(k), b, compress_type=zipfile.ZIP_DEFLATED)
    out = KAG/'batches'/name; out.mkdir(parents=True); (out/'payload.zip').write_bytes(s.getvalue())
    if where == 'kaggle':
        src = MAIN.replace('@@SHA@@', digest(s.getvalue())).replace('@@PAYLOAD@@', base64.b64encode(s.getvalue()).decode()); compile(src, 'train.py', 'exec')
        assert len(src) < 950000
        (out/'kernel').mkdir(); (out/'kernel/train.py').write_text(src)
        (out/'kernel/kernel-metadata.json').write_text(json.dumps(dict(id=USER+'/'+name, title=name, code_file='train.py', language='python', kernel_type='script',
            is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, dataset_sources=[USER+'/'+r for r in sets]+[USER+'/cae-p1-t4-runtime-v8'],
            kernel_sources=[], competition_sources=[], model_sources=[]), indent=1))
    print(name, where, len(jobs), 'runs, hours per lane by the displacement runs', [round(x, 2) for x in load], 'payload', digest(s.getvalue()))
    for l in lanes: print(l)

if __name__ == '__main__': build(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], sys.argv[4:])
