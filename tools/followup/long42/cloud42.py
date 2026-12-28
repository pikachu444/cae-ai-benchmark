from pack42 import *
import os,subprocess,sys,traceback,shutil
from contextlib import contextmanager
import msvcrt
REMOTE=os.environ['CAE_REMOTE']
SERVER=os.environ['CAE_SERVER']
SSH=['-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','ConnectTimeout=15','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=4']
def cmd(args,timeout=150):
    p=subprocess.run(args,stdin=subprocess.DEVNULL,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=timeout)
    if p.returncode:
        msg=p.stderr.decode('utf8','replace')
        safe=[l[:180] for l in msg.splitlines() if l.strip().startswith(('File "','AssertionError','TypeError','AttributeError','FileNotFoundError','ValueError','Permission denied','ssh:','scp:','ModuleNotFoundError','KeyError'))]
        raise RuntimeError(str(p.returncode)+' '+str(safe[-5:]))
    return p.stdout.decode('utf8','replace')
def ssh(s,timeout=150):return cmd(['ssh.exe',*SSH,SERVER,'cd '+REMOTE+' && '+s],timeout)
def scp(files,dest,timeout=300):return cmd(['scp.exe','-q',*SSH,*map(str,files),str(dest)],timeout)
def journal(**data):
    with (CLOUD/'events.jsonl').open('a',encoding='utf8') as fp:
        print(json.dumps(dict(at=stamp(),**data)),file=fp)
@contextmanager
def lock():
    CLOUD.mkdir(exist_ok=True)
    with (CLOUD/'controller.lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def held():
    return any((d/'STOP').exists() for d in (BASE,ROOT,ROOT/'control26',CLOUD))
def free(j):
    return (j['id'] not in old and not folder(j).exists() and not (scope(j)/'STOP').exists()
      and not (BASE/'verified'/(j['id']+'.json')).exists() and not (CLOUD/'verified'/(j['id']+'.json')).exists())
def permit(batch):
    st=read(BASE/'current.json');q=jobs()
    order={j['id']:i for i,j in enumerate(q)}
    return (not held() and st['current'] in order and st['stage'] not in ['stopped','finished','review']
      and time.time()-datetime.fromisoformat(st['at']).timestamp()<180 and
      all(order[j['id']]>order[st['current']]+2 and j['id'] not in st['review'] and free(j) for j in batch))
def state(d,stage,**data):
    prev=read(d/'state.json') if (d/'state.json').exists() else {}
    info=dict(prev,state=stage,checked=stamp(),**data)
    dump(d/'state.json',info)
    if prev.get('state')!=stage:
        journal(slug=d.name,state=stage)
        (BASE/'refresh').touch()
    return info
def reserve(batch):
    assert permit(batch)
    src,meta,info=build(batch)
    d=CLOUD/info['slug']
    d.mkdir()
    atomic(d/'train.py',src)
    dump(d/'kernel-metadata.json',meta);dump(d/'batch.json',info)
    assert permit(batch)
    for j in batch:
        f=folder(j)
        f.mkdir()
        with (f/'STOP').open('x',encoding='utf8') as fp:fp.write('Kaggle '+d.name+'\n')
    state(d,'RESERVED',reserved=stamp())
    return d
def valid(d):
    info=read(d/'batch.json')
    assert info['slug']==d.name and re.fullmatch('cae-long42-[a-z0-9-]+',d.name)
    assert sha(d/'train.py')==info['sha256']
    byid={j['id']:j for j in jobs()}
    for e in info['targets']:
        j=byid[e['id']];f=folder(j)
        assert (f/'STOP').read_text().strip()=='Kaggle '+d.name
        assert not any((f/k).exists() for k in ('run.json','result.json','resume.json','state.json'))
        receipt=BASE/'verified'/(j['id']+'.json')
        if receipt.exists():assert read(receipt).get('slug')==d.name
        assert read(BASE/'current.json')['current']!=j['id']
    return info
def transfer(d):
    info=valid(d)
    assert not held()
    ssh('umask 077 && mkdir -p long42/'+d.name)
    scp([HERE/'oracle42.py'],SERVER+':'+REMOTE+'/long42/')
    scp([d/n for n in ['train.py','batch.json','kernel-metadata.json']],SERVER+':'+REMOTE+'/long42/'+d.name+'/')
    assert not held()
    state(d,'SENDING')
    return query(d,'submit')
def remote(args):
    result=ssh('cd v2 && source out/review37/env.sh && export PATH="$(dirname "$api"):$HOME/.local/bin:$PATH" PYTHONPATH="$PWD/src:$PYTHONPATH" && "$api" -B ../long42/oracle42.py '+args,900)
    r,=[json.loads(line[8:]) for line in result.splitlines() if line.startswith('REPLY42 ')]
    return r
def query(d,action='status'):
    info=valid(d)
    if action=='submit':assert not held()
    r=remote(action+' '+d.name+' '+info['sha256'])
    st=r.pop('state')
    return state(d,st,**r)
def collect(d,response):
    info=valid(d);targets=info['targets'];checks=response['checks']
    assert response['state']=='COMPLETE' and response['private'] and response['version']==1
    required=('run.json','result.json','fields.pt','checkpoint.pt')
    assert set(checks)=={e['id']+'/'+n for e in targets for n in required}
    lookup={j['id']:j for j in jobs()}
    for target in targets:
        key=target['id'];j=lookup[key]
        out=folder(j)/'kaggle'
        staging=folder(j)/'incoming'
        if not out.exists():
            staging.mkdir(exist_ok=True)
            for name in required:
                remote_name=key+'/'+name
                local=staging/name
                if not local.exists() or sha(local)!=checks[remote_name]:
                    scp([SERVER+':'+REMOTE+'/long42/'+d.name+'/received/'+remote_name],local,timeout=900)
                assert sha(local)==checks[remote_name]
            staging.rename(out)
        for name in required:assert sha(out/name)==checks[key+'/'+name]
        receipt=record(j,dict(target,slug=d.name))
        journal(slug=d.name,state='validated',id=key,result=receipt['result_sha256'])
        (BASE/'refresh').touch()
    return state(d,'VERIFIED',finished=stamp())
def pulse():
    active=[]
    for d in sorted(CLOUD.glob('cae-long42-*')):
        v=read(d/'state.json')
        if v['state']!='VERIFIED':active.append((d,v))
    assert len(active)<=1
    if active:
        d,v=active[0];oldstate=v['state']
        if oldstate in ('ERROR','REFUSED','CANCEL_ACKNOWLEDGED','REVIEW','CANCEL_REQUESTED'):
            return 'review'
        if oldstate in ('RESERVED','NO_QUOTA','UNSUBMITTED','HOLD'):
            if held():return 'held'
            if oldstate=='NO_QUOTA' and remote('quota x x')['available']<15000:return 'quota'
            v=transfer(d)
        elif oldstate!='COMPLETE':
            v=query(d)
        if v['state']=='COMPLETE':
            try:collect(d,v)
            except (AssertionError,KeyError,ValueError):
                state(d,'REVIEW',reason='verification')
                raise
            return 'collected'
        if v['state']=='QUEUED' and (time.time()-datetime.fromisoformat(v['reserved']).timestamp())>3600:
            return 'longqueue'
        return 'poll'
    if held():return 'held'
    current=read(BASE/'current.json')
    if current['stage'] in ('finished','review') and not current['current']:return 'done'
    if time.time()-datetime.fromisoformat(current['at']).timestamp()>180:return 'held'
    for pair in allowed():
        batch=[j for j in choose(pair) if free(j)]
        if batch and permit(batch):
            if remote('quota x x')['available']<15000:return 'quota'
            if not permit(batch):return 'poll'
            d=reserve(batch)
            transfer(d)
            return 'sent'
    return 'done' if current['current'] and current['stage']!='stopped' else 'held'
def run():
    from render24 import publish
    assert sys.argv[1:]==[PIN] and sha(BASE/'queue.json')==PIN
    with lock():
        journal(state='start',pid=os.getpid())
        due=0;failed=0
        while True:
            try:
                event=pulse()
                dump(CLOUD/'monitor.json',dict(pid=os.getpid(),at=stamp(),event=event))
                if event in ['done','review','sent','collected'] or (BASE/'refresh').exists() or time.time()>due:
                    publish();due=time.time()+300
                if event in ('done','review'):
                    journal(state=event)
                    if event=='done' and (CLOUD/'task-owned.json').exists():
                        task='CAE-24k-Kaggle42'
                        if read(CLOUD/'task-owned.json')==dict(task=task,plan=PIN):
                            subprocess.run(['schtasks.exe','/Delete','/TN',task,'/F'],creationflags=subprocess.CREATE_NO_WINDOW,
                                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    return
                failed=0
                time.sleep(dict(quota=900,held=180,collected=10,longqueue=180).get(event,60))
            except Exception:
                failed+=1
                err=traceback.format_exc()[-1000:]
                dump(CLOUD/'monitor.json',dict(pid=os.getpid(),at=stamp(),event='retry',failed=failed))
                if failed<5 or failed%12==0:journal(state='retry',detail=err)
                time.sleep(min(300,30*failed))
if __name__=='__main__':
    assert __debug__
    run()
