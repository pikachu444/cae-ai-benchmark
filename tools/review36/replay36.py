"""Read only signed development packs and captured 8000-update GeoTransolver results."""
import sys, math, hashlib
import torch
from replay35 import (C, PC, V, data, rd, sha, record, table, dump, rows, now,
                      captured, Shell16, bind, field_diff, metric)
from nemo8.reference import physical, standard, future_label, loss
from dynamic10 import absolute_future

OUT = V/'out/review36'
EX = ('E09', 'E07', 'E08', 'E10')

def moments(u, y):
    assert u.shape == y.shape and u.shape[-1] == 3 and u.numel()
    u,y=u.double(),y.double()
    ref=float(y.square().sum())
    err=u-y
    return dict(n=y.numel(), sse=float(err.square().sum()), ref=ref,
        est=float(u.square().sum()), cross=float((u*y).sum()),
        y_peak=float(y.norm(dim=-1).max()), u_peak=float(u.norm(dim=-1).max()),
        **{f'sse_{d}':float(err[...,i].square().sum()) for i,d in enumerate('xyz')})

def job(ex):
    assert ex in EX
    q=rd(PC/'owners.json')['jobs']
    k,j=next((k,j) for k,j in q.items() if j['spec']['model']=='geotransolver' and j['spec']['ex']==ex)
    assert j['stage'] in ('verified','investigate') and j['spec']==rd(C/'roster.json')[k]
    p,r=captured(k,j)
    mf=(V/'out/review25' if ex=='E08' else C/'claims')/k/'manifest.json'
    assert sha(mf)==rd(p/'run.json')['manifest']
    app=rd(mf)
    meta=app['examples'][ex]
    assert set(meta['train']).isdisjoint(meta['val'])
    assert set(meta['files'])=={i+'.pt' for i in [ex,*meta['train'],*meta['val']]}
    assert app['selection29']['decisions']['geotransolver']=='adopt'
    return p,r,mf,app,meta

def check_data(app,meta,ex):
    for name,h in meta['files'].items():
        assert sha(data(ex)/name)==h
    for f in ['shell16.py','shared16.py','dynamic10.py']:
        path=V/('src' if f=='dynamic10.py' else 'tools/review16')/f
        assert sha(path)==app['files']['package/src/'+f]
    assert sha(V/'tools/review29/injection29.py')==app['files']['injection29.py']

def load(ex):
    p,r,mf,app,meta=job(ex)
    check_data(app,meta,ex)
    for key in ('fields','checkpoint'):
        assert sha(p/(key+'.pt'))==r[key+'_sha256']
    kw=dict(weights_only=True,map_location='cpu',mmap=True)
    cp=torch.load(p/'checkpoint.pt',**kw)
    for key in ('config_sha256','updates','trace','spec','run_id'):
        assert cp[key]==r[key]
    fields=torch.load(p/'fields.pt',**kw)
    assert list(fields)==meta['val']
    t=Shell16(data(ex),r['spec'],'cpu',{})
    bind(t,r['spec'],app,meta)
    assert t.meta['train']==meta['train'] and t.meta['val']==meta['val']
    assert len(t.pool)==len(set(t.pool))==sum(t.lengths[i] for i in meta['train'])
    t.model.load_state_dict(cp['state'],strict=True)
    t.model.eval()
    return t,fields,mf,r

@torch.inference_mode()
def replay(ex):
    path=OUT/ex
    if (path/'done.json').exists():
        return
    t,fields,mf,r=load(ex)
    stats=t.stats['position']
    config=dict(manifest=sha(mf),source=sha(__file__),checkpoint=r['checkpoint_sha256'],
        profile='training and validation only, every fourth frame',threads=1)
    run=record(path,config)
    cases,parts=[],[]
    for split in ['val','train']:
        for rid in t.meta[split]:
            a=t.case(rid)
            mesh=a['mesh']
            x=mesh.coords
            z=t.inputs(a)['x']
            assert torch.allclose(physical(z,stats),x,atol=0.00005)
            u,y,m=t.field(rid,lambda:None)
            assert torch.isfinite(u).all() and len(y)==t.lengths[rid]//4
            delta=None
            if split=='val':
                h=fields[rid]
                assert h['config']==r['config_sha256'] and h['mask']==hashlib.sha256(m.numpy().tobytes()).hexdigest()
                assert h['ticks']==list(range(2,2*len(y)+1,2))
                delta=field_diff(u,h['u_mm'],m)
                assert delta<0.005,(rid,delta)
                u=h['u_mm']
            ref=a['targets']['displacement']
            for i in range(1,len(ref)):
                pos=absolute_future(ref,x,i)
                assert torch.equal(pos,x+ref[i]) and 0<=future_label(i,t.horizon)<1
            target=standard(y+x,stats)
            pred=standard(u+x,stats)
            assert math.isclose(float(loss(pred,target)),float(((u-y)/stats[1]).square().mean()),rel_tol=0.001,abs_tol=1e-10)
            body=metric(u,y,m)
            cases.append(dict(id=rid,split=split,delta=delta,relative_pct=body['relative_pct'],
                mm=body['rmse_mm'],xmin=z.min().item(),xmax=z.max().item(),
                z_rms=float((y[:,m]/stats[1]).square().mean().sqrt()),**moments(u[:,m],y[:,m])))
            for part in mesh.node_part.unique():
                mask=mesh.node_part==part
                group='body' if m[mask].all() else 'other'
                assert bool(m[mask].all()) or not bool(m[mask].any())
                for i in range(len(y)):
                    diff=((u[i,mask]-y[i,mask])/stats[1]).double()
                    parts.append(dict(id=rid,split=split,ms=(i+1)*2,part=int(part),group=group,
                        norm_sse=float(diff.square().sum()),**moments(u[i,mask],y[i,mask])))
            print(now(),ex,rid,len(cases),delta,flush=True)
        table(path/(split+'.csv'),[c for c in cases if c['split']==split])
    assert t.samples==0
    val=[c for c in cases if c['split']=='val']
    assert abs(sum(c['relative_pct'] for c in val)/len(val)-r['relative_pct'])<1e-6
    table(path/'detail.csv',parts)
    table(path/'trace.csv',r['trace'])
    dump(path/'done.json',dict(at=now(),run=run['config_sha256'],scale=stats[1].tolist(),
        horizon=t.horizon,pool=len(t.pool),delta=max(c['delta'] for c in val),
        files={f.name:sha(f) for f in path.glob('*.csv')}))

def assigned(args):
    # Use --separate-e10 with long36.py. A process never guesses that a
    # preexisting but incomplete run is dead or silently counts it as complete.
    if args == ['--development', '--separate-e10']:
        return tuple(ex for ex in EX if ex!='E10')
    if args != ['--development']:
        raise ValueError('expected --development [--separate-e10]')
    return EX


if __name__=='__main__':
    assert __debug__
    torch.set_num_threads(1)
    for ex in assigned(sys.argv[1:]):
        replay(ex)
