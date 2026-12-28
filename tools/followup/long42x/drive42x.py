"""Server side of the extra Kaggle runs: build a batch, take its runs on the laptop, submit, collect.

    drive42x.py build SLUG LANES.json   LANES: [[id, id, ...], [...]] one list per process, two GPUs in turn
    drive42x.py send SLUG NEED SECONDS KEEP
    drive42x.py watch SLUG              until finished, then checks and files the results
Run in Phase01/v2 with env.sh. Each step refuses to run twice.
"""
import hashlib, json, re, subprocess, sys, time
from pathlib import Path
K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
from nemo42 import DATA, MODELS, bundle, digest, pack, worker
import os
LAP = os.environ['CAE_LAPTOP']; SSH = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=20']
LPY = os.environ['CAE_LAPTOP_PY']
BASE = 'CAE-Oracle/review20/long42'; MINE = 'CAE-Oracle/review20/long42x'
R = K/'ref'
QUEUE = {j['id']: j for j in json.loads((R/'queue.json').read_text())}
OUT = ('run.json', 'result.json', 'fields.pt', 'checkpoint.pt')
dump = lambda p, v: (p.parent.mkdir(parents=True, exist_ok=True), p.with_suffix('.tmp').write_text(json.dumps(v, indent=1)), p.with_suffix('.tmp').replace(p))


def sh(args, timeout=600):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if p.returncode: raise RuntimeError((p.stderr or p.stdout)[-900:])
    return p.stdout


def lap(*args):
    out = sh(['ssh', *SSH, LAP, f'{LPY} -X utf8 -B {MINE.replace("/", chr(92))}\\lap42x.py ' + ' '.join(map(str, args))], 900)
    line, = [l for l in out.splitlines() if l.startswith('REPLY42 ')]
    return json.loads(line[8:])


def scp(src, dst, timeout=1800):
    sh(['scp', '-q', '-r', *SSH, *map(str, src if isinstance(src, list) else [src]), str(dst)], timeout)


MAIN = r'''
    lanes=json.loads('@@LANES@@');live={};codes={}
    waiting=[list(l) for l in lanes]
    while live or any(waiting):
        for i,l in enumerate(waiting):
            if i in live and live[i][0].poll() is not None:
                p,slot=live.pop(i);codes[slot]=p.returncode;print("LONG42 returned",slot,p.returncode,flush=True)
            if i not in live and l:
                slot=l.pop(0);live[i]=(start(slot,i%n),slot)
        time.sleep(3)
    print("LONG42 exit",json.dumps(codes),flush=True)
    Path("exit.json").write_text(json.dumps(codes))
'''


def build(slug, lanes_file):
    assert re.fullmatch('cae-long42-x[a-z0-9-]*', slug)
    lanes = json.loads(Path(lanes_file).read_text()); ids = [i for l in lanes for i in l]
    assert len(ids) == len(set(ids)) and all(QUEUE[i]['model'] in MODELS for i in ids)
    d = K/'batches'/slug; d.mkdir(parents=True)
    files = {'worker_nemo.py': worker((R/'long42/entry.py').read_text(), (R/'long42/t4_worker.py').read_text()).encode()}
    assert digest((R/'long42/entry.py').read_bytes()) == QUEUE[ids[0]]['entry']
    runs, targets, groups = [], [], {}
    for slot, i in enumerate(ids):
        j = QUEUE[i]; h = d/'approved'/i; h.mkdir(parents=True)
        for n in ('application.json', 'plan.json'): scp(f"{LAP}:{BASE}/{j['ex']}/{j['model']}/{n}", h/n)
        ab, pb = (h/'application.json').read_bytes(), (h/'plan.json').read_bytes()
        app, plan = json.loads(ab), json.loads(pb)
        assert digest(ab) == j['manifest'] == plan['application'] and digest(pb) == j['plan'] and app['commit'] == j['commit']
        meta = app['examples'][j['ex']]
        assert meta['val'] == j['val'] and len(meta['train']) == j['train_count'] and plan['jobs'][i]['spec'] == j['spec']
        src = {k: (R/'files'/k).read_bytes() for k in app['files'] if (R/'files'/k).exists()}
        b = bundle(app, plan, i, src, slug, slot, j['entry'], j['manifest'], j['plan'])
        for k in b['files']: assert files.setdefault(k, src[k]) == src[k]
        runs.append(b); groups[meta['group']] = meta['data']
        targets.append(dict(id=i, slot=slot, payload=digest(json.dumps(b, sort_keys=True, allow_nan=False).encode())))
    n = iter(range(len(ids))); slots = [[next(n) for _ in l] for l in lanes]
    src, meta = pack(files, runs, MAIN.replace('@@LANES@@', json.dumps(slots)), slug, groups, json.loads((R/'extra/runtime-receipt.json').read_text()))
    (d/'train.py').write_bytes(src)
    dump(d/'kernel-metadata.json', meta)
    dump(d/'batch.json', dict(slug=slug, targets=targets, datasets=groups, sha256=digest(src), lanes=lanes))
    print('built', slug, len(src), 'bytes', slots)


def kag(*args):
    return sh([sys.executable, '-B', str(K/'submit42.py'), *map(str, args)], 1800)


def send(slug, need, seconds, keep):
    d = K/'batches'/slug; info = json.loads((d/'batch.json').read_text())
    assert not (d/'attempt.json').exists() and digest((d/'train.py').read_bytes()) == info['sha256']
    if not (d/'reserved.json').exists():
        r = lap('reserve', slug, need, *[t['id'] for t in info['targets']])
        assert set(r['ids']) == {t['id'] for t in info['targets']}
        dump(d/'reserved.json', r)
    print(kag('submit', d, seconds, keep))


def watch(slug):
    d = K/'batches'/slug; info = json.loads((d/'batch.json').read_text()); wait = 120
    while True:
        try: s = re.search(r'STATE (\w+)', kag('status', d)).group(1)
        except Exception as e: s = 'UNKNOWN'; print(time.ctime(), str(e)[-200:], flush=True)
        dump(d/'status.json', dict(state=s, at=time.time()))
        if s not in ('QUEUED', 'RUNNING', 'UNKNOWN', 'NEW_SCRIPT'): break
        time.sleep(wait); wait = min(600, wait+60)
    print(time.ctime(), slug, s, flush=True)
    names = [t['id']+'/'+n for t in info['targets'] for n in OUT]
    kag('fetch', d, '^(?:'+'|'.join(map(re.escape, names))+r'|exit\.json|.*\.log)$')
    got = d/'received'; good = [t for t in info['targets'] if all((got/t['id']/n).exists() for n in OUT)]
    checks = {t['id']+'/'+n: digest((got/t['id']/n).read_bytes()) for t in good for n in OUT}
    dump(d/'checks.json', checks)
    bad = [t['id'] for t in info['targets'] if t not in good]
    if bad or s != 'COMPLETE':
        dump(d/'review.json', dict(state=s, missing=bad)); print('REVIEW', s, bad, flush=True)
        return
    now = time.strftime('%Y-%m-%dT%H:%M:%S+09:00', time.gmtime(time.time()+9*3600))
    dump(d/'state.json', dict(state='VERIFIED', private=True, version=1, checks=checks, checked=now, finished=now,
                              reserved=json.loads((d/'reserved.json').read_text())['at']))
    sh(['ssh', *SSH, LAP, f'if not exist {MINE.replace("/", chr(92))}\\{slug}\\files mkdir {MINE.replace("/", chr(92))}\\{slug}\\files'])
    for t in good: scp(got/t['id'], f'{LAP}:{MINE}/{slug}/files/')
    scp([d/n for n in ('batch.json', 'kernel-metadata.json', 'train.py', 'state.json')], f'{LAP}:{MINE}/{slug}/')
    r = lap('deliver', slug); dump(d/'delivered.json', r); print('DELIVERED', r, flush=True)


if __name__ == '__main__':
    dict(build=build, send=send, watch=watch)[sys.argv[1]](*sys.argv[2:])
