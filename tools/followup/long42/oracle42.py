"""Run in Phase01/v2 with the established Kaggle environment. Never upload credentials."""
from pathlib import Path
import json, sys, re, hashlib, time, os, fcntl, contextlib, io
from operator8 import api, quota, metadata, OWNER
def live(ref,t):
    import signal
    def cutoff(*args):raise TimeoutError()
    old=signal.signal(signal.SIGALRM,cutoff)
    signal.alarm(7)
    points={}
    try:
        keys={a['id'] for a in t['targets']}
        for row in api.kernels_logs_stream(ref):
            for key,stage,step in re.findall(r'LONG42 (long42-lite-[A-Za-z0-9-]+) (ready|validated|complete) (\d+)',str(row.get('data',''))):
                if key in keys and 0<=int(step)<=24000 and int(step)%200==0:
                    points[key]=dict(stage=stage,step=int(step))
    except Exception:pass
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,old)
    return points
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj))
    t.replace(p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def push(d,t):
    slug=t['slug'];ref=OWNER+'/'+slug
    assert OWNER=='pikachu444'
    meta=read(d/'kernel-metadata.json')
    assert meta['id']==ref and meta['title']==slug and meta['code_file']=='train.py'
    assert meta['is_private'] is True and meta['enable_internet'] is False and meta['enable_gpu'] is True
    assert not meta['kernel_sources'] and not meta['competition_sources'] and not meta['model_sources']
    assert sha(d/'train.py')==t['sha256']
    assert all(re.fullmatch(r'long42-lite-(?:5|29)M-(?:E0[4689]|E[89]|0[129])-24k',a['id']) for a in t['targets'])
    if (d/'attempt.json').exists():return
    assert len(t['targets']) in (1,2)
    for name in ['cae-v16-r28-phone','cae-v16-crash-impact']:
        assert read(Path('out/review10')/name/'terminal.json')['state']=='cancelAcknowledged'
    datasets={s.ref for s in api.dataset_list(mine=True,search='cae') if s.is_private and s.current_version_number==1}
    refs=set()
    for group,digest in t['datasets'].items():
        assert group in ['dynamic','thermal','housing','side','beam','phone']
        receipt=read(Path('out/review10/datasets')/group/'receipt.json')
        assert receipt['sha256']==digest and receipt['ref'] in datasets and receipt['blob']=='cae10_'+group+'.bin'
        refs.add(receipt['ref'])
    assert refs==set(meta['dataset_sources'])
    assert not any(k.ref==ref for k in api.kernels_list(mine=True,search='long42',page_size=50))
    q=quota()
    available=q['allowed_s']-q['reserved_s']-q['used_s']
    timeout=int(min(21600,available-600))
    if timeout<14400:return 'NO_QUOTA'
    if (d.parent/'STOP').exists() or (d/'STOP').exists():return 'HOLD'
    with (d/'attempt.json').open('x') as f:json.dump(dict(at=time.time(),quota=q,timeout=timeout,sha256=t['sha256']),f)
    reply=api.kernels_push(str(d),timeout=str(timeout),acc='NvidiaTeslaT4')
    if reply.error or reply.invalid_dataset_sources:
        write(d/'refusal.json',dict(error=str(reply.error)[:350],datasets=reply.invalid_dataset_sources))
        return 'REFUSED'
    write(d/'reply.json',dict(at=time.time(),version=reply.version_number,id=reply.kernel_id,ref=reply.ref))
def handle(action,slug,digest):
    if action=='quota':
        q=quota()
        return dict(available=q['allowed_s']-q['used_s']-q['reserved_s'],reset=q['reset'])
    assert re.fullmatch('cae-long42-[a-z0-9-]+',slug)
    d=Path(__file__).resolve().parent/slug
    with (d.parent/'guard.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        t=read(d/'batch.json')
        assert t['slug']==slug and digest==t['sha256'] and sha(d/'train.py')==digest
        if action=='submit' and not (d/'attempt.json').exists():
            state=push(d,t)
            if state:return dict(state=state)
        if (d/'refusal.json').exists():return dict(state='REFUSED')
        if not (d/'attempt.json').exists():return dict(state='UNSUBMITTED')
        assert read(d/'attempt.json')['sha256']==digest
        m=metadata(slug)
        assert m['ref']==OWNER+'/'+slug and m['is_private'] and m['enable_gpu'] and not m['enable_internet']
        assert m['current_version_number']==1 and m['machine_shape']=='NvidiaTeslaT4'
        if (d/'reply.json').exists():
            reply=read(d/'reply.json')
            assert reply['version']==1 and int(reply['id'])==int(m['id'])
        state=api.kernels_status(m['ref']).status.name
        info=dict(state=state,kernel=m['id'],version=1,at=time.time(),private=True)
        if state=='RUNNING':
            points=live(m['ref'],t)
            if points:info.update(points=points,log_at=time.time())
        if state=='COMPLETE':
            output=d/'received'
            names=[e['id']+'/'+k for e in t['targets'] for k in ('run.json','result.json','fields.pt','checkpoint.pt')]
            if not (d/'checks.json').exists():
                pattern=r'^(?:'+'|'.join(map(re.escape,names))+r')$'
                api.kernels_output(m['ref'],str(output),file_pattern=pattern,force=True,quiet=True,page_size=50)
                checks={n:sha(output/n) for n in names}
                for e in t['targets']:
                    sub=output/e['id']; r=read(sub/'result.json');cfg=read(sub/'run.json')
                    assert cfg['payload']==e['payload'] and cfg['slug']==slug and cfg['slot']==e['slot']
                    assert r['updates']==24000 and r['id']==e['id'] and r['machine']=='Kaggle T4'
                    assert r['config_sha256']==sha(sub/'run.json')
                    for k in ['fields','checkpoint']:assert r[k+'_sha256']==checks[e['id']+'/'+k+'.pt']
                write(d/'checks.json',checks)
            info['checks']=read(d/'checks.json')
        write(d/'status.json',info)
        return info
if __name__=='__main__':
    assert __debug__
    with contextlib.redirect_stdout(io.StringIO()):
        response=handle(*sys.argv[1:])
    print('REPLY42 '+json.dumps(response))
