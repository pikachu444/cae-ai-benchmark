"""One local owner for the finite, pre-registered 24,000 update comparison."""
from dataset import *
import traceback,subprocess,ctypes,shutil,sys
from contextlib import ExitStack
sys.path.insert(0,str(ROOT))
import psutil
from long39 import mutex,Busy,LOCKS
from memory25 import Watermark
from ctypes import windll
TASK='CAE-24k-Long42'
NOUI=subprocess.CREATE_NO_WINDOW
def log(action,**details):
    with (BASE/'events.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(dict(at=stamp(),action=action,**details),ensure_ascii=False),file=f,flush=True)
def busy():
    try:
        with ExitStack() as held:
            for path in LOCKS: held.enter_context(mutex(path))
    except Busy:return True
    # Also avoid an orphaned GPU child if its SSH/launcher parent ended unexpectedly.
    for p in psutil.process_iter(['name','cmdline']):
        if (p.info['name'] or '').lower() not in ('python.exe','pythonw.exe'):continue
        args=' '.join(p.info['cmdline'] or []).lower()
        if ('long42' in args and 'entry.py' in args and (' child ' in args or ' start ' in args)) or ('long39.py' in args and ' child ' in args):return True
    return False
def safe_read(p):
    try:return read(p)
    except (FileNotFoundError,PermissionError,ValueError):return {}
def stopped():
    return any((d/'STOP').exists() for d in [ROOT,BASE,ROOT/'control26'])
def mains():
    battery=psutil.sensors_battery()
    return battery is None or battery.power_plugged
def execute(j):
    assert j['id'] not in old and not (folder(j)/'result.json').exists() and not (folder(j)/'STOP').exists()
    assert not (folder(j)/'kaggle').exists() and not (BASE/'verified'/(j['id']+'.json')).exists()
    assert sha(HERE/'entry.py')==j['entry'] and sha(scope(j)/'application.json')==j['manifest']
    env=os.environ.copy()
    if j['limit']:
        env['PYTORCH_CUDA_ALLOC_CONF']='garbage_collection_threshold:0.9,per_process_memory_fraction:%.2f'%j['limit']
    with (BASE/'driver.log').open('ab') as f:
        return subprocess.Popen([str(PY),'-X','utf8','-Bu',str(HERE/'entry.py'),'start',j['id']],cwd=ROOT,
                         stdin=subprocess.DEVNULL,stdout=f,stderr=f,env=env,creationflags=NOUI)
def run():
    queue=jobs()
    assert sha(BASE/'queue.json')==sys.argv[1]
    pending=[];good={};bad={};pr=None;last=None;last_doc=0;done_doc=False
    for j in queue:
        if (folder(j)/'result.json').exists() or (BASE/'verified'/(j['id']+'.json')).exists():
            try:good[j['id']]=record(j)
            except Exception:
                bad[j['id']]='verification'
                log('verification_error',id=j['id'],detail=traceback.format_exc()[-950:])
        else:
            assert j['id'] not in old
            pending.append(j)
    log('owner',pid=os.getpid(),verified=len(good),remaining=len(pending))
    retry={};quiet=0;prev=None;live=None
    while True:
        power=mains()
        windll.kernel32.SetThreadExecutionState(0x80000001 if power and pending and not stopped() else 0x80000000)
        j=pending[0] if pending else None
        what=j['id'] if j else None
        s={};stage='finished' if not bad else 'review'
        if j:
            d=folder(j)
            if pr is not None and pr.poll() is not None:
                log('returned',id=what,code=pr.returncode)
                if pr.returncode and not (d/'result.json').exists() and not (d/'fault.json').exists() and not stopped() and not busy():
                    retry[what]=retry.get(what,0)+1
                pr=None
            locked=pr is not None or busy()
            s=safe_read(d/'state.json')
            if locked:
                quiet=0
                stage=s.get('stage','loading') if (d/'run.json').exists() else 'waiting_for_slot'
            elif (d/'result.json').exists() or (BASE/'verified'/(what+'.json')).exists():
                try:
                    item=record(j);good[what]=item
                    log('verified',id=what,relative_pct=item['relative_pct'],rmse_mm=item['rmse_mm'])
                except Exception:
                    bad[what]='verification'
                    log('verification_error',id=what,detail=traceback.format_exc()[-950:])
                pending.pop(0);quiet=0;continue
            elif stopped():stage='stopped'
            elif (d/'fault.json').exists() or (d/'STOP').exists() or retry.get(what,0)>=2:
                bad[what]='stopped' if (d/'STOP').exists() else 'fault'
                log('needs_review',id=what,reason=bad[what])
                pending.pop(0);quiet=0;continue
            elif not power:stage='waiting_for_ac'
            elif shutil.disk_usage(BASE).free<6*2**30:stage='waiting_for_disk'
            elif not Watermark.recovered(psutil.virtual_memory().available):stage='waiting_for_memory'
            else:
                stage='queued';quiet+=1
                if quiet>=2 and not busy() and not stopped():
                    if not (d/'result.json').exists():
                        pr=execute(j);quiet=0;stage='loading'
                        log('launch',pid=pr.pid,id=what,checkpoint=(d/'resume.json').exists())
            if stage in ['training','rolling','ready','validated','loading']:stage='running'
        status=dict(at=stamp(),owner_pid=os.getpid(),stage=stage,current=what,step=s.get('step',0),
                    total=102,updates=24000,reused=4,verified=len(good),new=len(good)-4,
                    outstanding=len(pending),review=bad,last_checked=(s.get('trace') or [None])[-1],
                    seconds_estimate=sum(t['seconds'] for t in pending)-(j['seconds']*s.get('step',0)/24000 if j else 0),
                    worker_at=stamp(s['at']) if s.get('at') else None)
        dump(BASE/'current.json',status)
        sig=(what,stage,len(good),len(bad))
        if sig!=prev:log('state',status=status);prev=sig
        if (HERE/'publish.py').is_file() and (sig!=last or (pending and time.time()-last_doc>=600) or (BASE/'refresh').exists()):
            try:
                with (BASE/'documents.log').open('ab') as f:
                    subprocess.run([str(PY),'-X','utf8','-Bu',str(HERE/'publish.py')],cwd=PROJECT,
                      stdin=subprocess.DEVNULL,stdout=f,stderr=f,creationflags=NOUI,check=True,timeout=150)
                last=sig;last_doc=time.time()
                (BASE/'refresh').unlink(missing_ok=True)
                log('published',count=len(good),current=what)
            except Exception:
                log('publish_error',detail=traceback.format_exc()[-700:])
                time.sleep(15)
        if not pending and last==sig:
            dump(BASE/'closure.json',status)
            log('closed',complete=len(good),review=bad)
            # Only unregister this finite queue's own startup trigger, once its report is written.
            if (BASE/'task-owned.json').exists() and read(BASE/'task-owned.json')=={'task':TASK,'plan':sys.argv[1]}:
                subprocess.run(['schtasks.exe','/Delete','/TN',TASK,'/F'],creationflags=NOUI,
                             stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            return
        if stage=='stopped' and last==sig:return
        time.sleep(12)
if __name__=='__main__':
    assert __debug__
    try:
        with mutex(BASE/'owner.lock'):
            try:run()
            finally:windll.kernel32.SetThreadExecutionState(0x80000000)
    except Busy:pass
    except Exception:
        log('owner_error',detail=traceback.format_exc()[-1600:])
        raise
