"""Run the E07 stress and plastic-strain trial on the laptop, one run at a time, after the 102 main runs.

    python lap_stress42.py prepare PAYLOAD.zip SHA256    unpack the code of the Kaggle kernel and check every input
    python lap_stress42.py try                           two CPU updates of one model, only with 2 GB of memory free
    python lap_stress42.py run                           all runs; continues where it stopped (scheduled task, on demand)
    python lap_stress42.py state                         one line of JSON

The payload, options and order are those of the Kaggle kernel. `run` refuses to start until 102 receipts exist and the
main queue is closed, and holds the same locks as the main training. Stop: a file STOP in this folder.
"""
import ctypes, hashlib, json, os, shutil, subprocess, sys, time, zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent; NOTE = HERE.parent; ROOT = HERE/'root'; OUT = HERE/'out'; MAIN = NOTE/'long42'
CASES = HERE/'cases' if (HERE/'cases').exists() else NOTE/'cases'  # study 2 designs with stress come with the batch
VENDOR = os.environ['CAE_VENDOR']  # folder with PhysicsNeMo
LOCKS = [HERE/'owner.lock', NOTE/'worker.lock', *[NOTE/'control26'/f'seat-{i}.lock' for i in range(2)]]
NOUI = subprocess.CREATE_NO_WINDOW
GB = 10**9
sha = lambda p: hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
free = lambda: psutil.virtual_memory().available


def log(*a):
    with (HERE/'run.log').open('a', encoding='utf8') as f: print(time.strftime('%Y-%m-%d %H:%M:%S'), *a, file=f, flush=True)


@contextmanager
def mutex(path):
    import msvcrt
    with path.open('a+b') as f:
        f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def model_file(m):
    return MAIN/'E07'/m/f'long42-{m}-E07-24k'/'kaggle/checkpoint.pt'


def check():
    p = read(ROOT/'plan.json')
    for n, h in p['cases'].items(): assert sha(CASES/n) == h, n
    for m, h in p['start'].items(): assert sha(model_file(m)) == h, m
    return p


def main_done():
    return (MAIN/'closure.json').exists() and len(list((MAIN/'verified').glob('*.json'))) == 102


def stopped():
    return (HERE/'STOP').exists()


def order(p):
    names = [n for lane in p['lanes'] for n in lane]
    return sorted(names, key=lambda n: ('ABDC'.index(n[0]), p['jobs'][n]['hours'])) if p['start'] else names


def command(p, name, out, device='cuda', updates=None):
    j = p['jobs'][name]
    args = [sys.executable.replace('pythonw', 'python'), '-X', 'utf8', '-Bu', str(ROOT/'train_stress42.py'), '--application', str(next(f for f in (ROOT/'app'/(name+'.json'), ROOT/'app'/(j['model']+'.json')) if f.exists())),
            '--id', j['id'], '--mode', j['mode'], '--updates', str(updates or j['updates']), *(['--rate', repr(j['rate'])] if j['rate'] else []), '--vm-weight', repr(j['vm']),
            '--plastic-weight', repr(j['plastic']), '--device', device, '--out', str(out), '--cases', str(CASES)]
    if j['mode'] == 'continue': args += ['--checkpoint', str(model_file(j['model']))]
    if j['eps_scale']: args += ['--eps-scale', repr(j['eps_scale'])]
    env = dict(os.environ, PYTHONPATH=VENDOR, CUDA_MODULE_LOADING='LAZY', TORCH_COMPILE_DISABLE='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', WANDB_MODE='offline', HF_HUB_OFFLINE='1')
    return args, env


def watch(args, env, out, floor):
    """Run one worker. End it when memory is short, as the main training pauses; it saves every 400 updates."""
    with (out/'log.txt').open('a', encoding='utf8') as f:
        p = subprocess.Popen(args, env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, creationflags=NOUI)
        low = None; least = free(); began = time.time()
        while p.poll() is None:
            m = free(); least = min(least, m); now = time.time()
            low = None if m >= floor else (low or now)
            early = now-began < 90  # loading: give Windows time to move idle programs out of memory
            if stopped() or (m < floor*.6 and not early) or (low and now-low >= (60 if early else 10)):
                for c in psutil.Process(p.pid).children(recursive=True): c.kill()  # the venv launcher starts the real interpreter
                p.kill(); p.wait()
                return ('stop' if stopped() else 'memory'), least
            time.sleep(1)
    return p.returncode, least


def prepare(payload, want):
    assert sha(payload) == want and not (OUT.exists() and any(OUT.iterdir()))
    shutil.rmtree(ROOT, ignore_errors=True)
    with zipfile.ZipFile(payload) as z: z.extractall(ROOT)
    p = check(); print('ready', len(p['jobs']), 'runs', order(p))


def attempt():
    assert free() > 2*GB, 'not enough free memory for a test'
    p = check(); out = HERE/'try'; shutil.rmtree(out, ignore_errors=True); out.mkdir()
    t = time.time(); r = watch(*command(p, order(p)[0], out, 'cpu', 2), out, 1.3*GB)
    print('try', r, round(time.time()-t), 's'); print((out/'log.txt').read_text(encoding='utf8')[-1500:])


def run():
    if not main_done(): log('refused: the main runs are not finished'); return 3
    try:
        with ExitStack() as held:
            for path in LOCKS: held.enter_context(mutex(path))
            p = check(); OUT.mkdir(exist_ok=True); log('start', len(p['jobs']), 'runs'); bad = []
            for name in order(p):
                out = OUT/name; out.mkdir(exist_ok=True); fails = pauses = again = 0
                while not (out/'result.json').exists() and not stopped():
                    battery = psutil.sensors_battery(); power = battery is None or battery.power_plugged
                    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if power else 0x80000000)  # no sleep; the display may turn off
                    if not power or free() < .75*GB or time.time() < again: time.sleep(15); continue
                    (HERE/'now.json').write_text(json.dumps(dict(run=name, pid=os.getpid(), at=time.time(), pauses=pauses)))
                    code, least = watch(*command(p, name, out), out, .5*GB); log(name, code, 'least free GB', round(least/GB, 2))
                    if code == 'memory': pauses += 1; again = time.time()+min(60*pauses, 600)  # Windows moves idle programs out of memory meanwhile
                    elif code not in (0, 'stop'): fails += 1
                    if fails >= 2 or pauses >= 150: bad.append(name); break
                if stopped(): log('stopped by file'); return 4
                if (out/'result.json').exists():
                    for f in out.glob('state-*.pt'): f.unlink()
            done = sum((OUT/n/'result.json').exists() for n in p['jobs'])
            (HERE/'done.json').write_text(json.dumps(dict(done=done, total=len(p['jobs']), review=bad, at=time.time()))); log('finished', done, 'review', bad)
    except OSError as e: log('busy or unreadable:', e); return 5
    finally: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    return 0


def state():
    try:
        with mutex(HERE/'owner.lock'): active = False
    except OSError: active = True
    print('STRESSLAP '+json.dumps(dict(main=main_done(), verified=len(list((MAIN/'verified').glob('*.json'))), closed=(MAIN/'closure.json').exists(), active=active,
        done=read(HERE/'done.json') if (HERE/'done.json').exists() else None, runs=len(list(OUT.glob('*/result.json'))),
        now=read(HERE/'now.json') if (HERE/'now.json').exists() else None, ready=(ROOT/'plan.json').exists())))


if __name__ == '__main__':
    sys.exit(dict(prepare=prepare, run=run, state=state, **{'try': attempt})[sys.argv[1]](*sys.argv[2:]))
