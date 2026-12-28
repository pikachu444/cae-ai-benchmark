"""Short private trial: do the five PhysicsNeMo models run on a Kaggle T4, how fast and with how much memory?"""
import json, sys
from pathlib import Path
K = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(K))
from nemo42 import *

R = K / 'ref'
entry = (R / 'long42/entry.py').read_text(); t4 = (R / 'long42/t4_worker.py').read_text()
queue = {j['id']: j for j in json.loads((R / 'queue.json').read_text())}
runs, order = [], []
files = {'worker_nemo.py': worker(entry, t4).encode()}
SLUG = 'cae-long42-probe-nemo'


def add(ex, model):
    f = R / 'apps' / f'{ex}-{model}.app.json'
    app = json.loads(f.read_text())
    key = ('long39' if (ex, model) == ('E01', 'transolver') else 'long42') + f'-{model}-{ex}-24k'
    j = queue[key]
    g = R / 'apps' / f'{ex}-{model}.plan.json'
    plan = json.loads(g.read_text()) if g.exists() else {'jobs': {key: dict(id=key, spec=j['spec'], updates=24000)}}
    assert digest(f.read_bytes()) == j['manifest'] or ex == 'E01' and model == 'transolver'
    assert plan['jobs'][key]['spec'] == j['spec'] and app['examples'][ex]['val'] == j['val']
    src = {}
    for k, v in app['files'].items():
        p = R / 'files' / k
        if p.exists():
            src[k] = p.read_bytes()
    b = bundle(app, plan, key, src, SLUG, len(runs), j['entry'], digest(f.read_bytes()), 'probe')
    for k in b['files']:
        assert files.setdefault(k, src[k]) == src[k]
    runs.append(b)
    return len(runs) - 1


slots = {(ex, m): add(ex, m) for ex in ('E01', 'E10', 'E9', '09') for m in MODELS if not (m == 'meshgraphnet_ar' and ex in ('E9', '09'))}
cases = [dict(slot=slots['E01', m], updates=200, score=True, case=f'E01 {m} first200') for m in MODELS]
cases += [dict(slot=s, updates=60, score=True, case=f'{ex} {m} speed') for (ex, m), s in slots.items() if ex != 'E01']
cases.sort(key=lambda c: 'geo' in c['case'])
pairs = [dict(slot=slots['E01', m], updates=100, score=False, case=f'E01 {m} shared') for m in ('transolver', 'meshgraphnet', 'geotransolver')]
main = r'''
    import shutil
    cases=json.loads('@@CASES@@');pairs=json.loads('@@PAIRS@@');HARD=began+4500
    def go(slot,gpu,case,tag):
        # Every process stages its own copy of the data.
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        log=open(f"case-{tag}.log","w");where=root/("run-"+tag);where.mkdir()
        return subprocess.Popen([sys.executable,"-Bu",str(root/"worker_nemo.py"),str(slot),json.dumps(case)],env=env,stdout=log,stderr=log,cwd=where),time.time(),case,tag
    def finish(item):
        p,t,case,tag=item
        if p.poll() is None:
            if time.time()-t<900 and time.time()<HARD:return False
            p.kill();p.wait()
        for d in root.glob(f"cases*-{p.pid}"):shutil.rmtree(d)
        text=Path(f"case-{tag}.log").read_text(errors="replace")
        rows=[json.loads(l[6:]) for l in text.splitlines() if l.startswith("PROBE ")]
        row=dict(rows[-1] if rows else {},case=case["case"],tag=tag,code=p.returncode,wall_s=round(time.time()-t,1))
        if not rows:row["tail"]=text[-700:]
        results.append(row);print("PROBE "+json.dumps(row),flush=True)
        Path("probe.json").write_text(json.dumps(results,indent=1))
        return True
    results=[];left=list(cases);live={}
    while left or live:
        for g in range(n):
            if g in live and finish(live[g]):del live[g]
            if g not in live and left and time.time()<HARD:
                c=left.pop(0);live[g]=go(c["slot"],g,c,f"{len(results)}-{g}-{len(left)}")
        if time.time()>=HARD:left=[]
        time.sleep(1)
    # Two copies of one case on the same GPU, with the other GPU idle or running another pair.
    for i,c in enumerate(pairs):
        if time.time()+600>HARD:break
        both=[go(c["slot"],0,c,f"pair{i}-{k}") for k in range(2)]
        while both:
            both=[b for b in both if not finish(b)];time.sleep(1)
    print("LONG42 probe end",round(time.time()-began),flush=True)
'''.replace('@@CASES@@', json.dumps(cases)).replace('@@PAIRS@@', json.dumps(pairs))
groups = {b['app']['examples'][b['plan']['jobs'][k]['spec']['ex']]['group'] for b in runs for k in b['plan']['jobs']}
runtime = json.loads((R / 'extra/runtime-receipt.json').read_text())
src, meta = pack(files, runs, main, SLUG, groups, runtime)
out = K / 'probe/out'
(out / 'train.py').write_bytes(src)
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
(out / 'worker_nemo.py').write_bytes(files['worker_nemo.py'])
print(len(src), digest(src), len(cases), 'cases', sorted(files)[:8], groups)
