"""Measure the residual prediction unit using development packs only."""
import sys
from statistics import mean
from dynamic10 import load_case
from replay36 import job, check_data, data, OUT, EX, torch, sha, dump, record, table, moments, rd
from nemo8.reference import future_label
from injection29 import schedule


def unit(records):
    assert records
    power=sum(a['energy'] for a in records)/sum(a['n'] for a in records)
    assert power>0
    return power**0.5


def measure(ex):
    p,result,mf,app,meta=job(ex)
    check_data(app,meta,ex)
    saved=torch.load(p/'fields.pt',map_location='cpu',weights_only=True,mmap=True)
    assert sha(p/'fields.pt')==result['fields_sha256'] and list(saved)==meta['val']
    cfg=torch.load(data(ex)/(ex+'.pt'),map_location='cpu',weights_only=True)
    avg,std=cfg['stats']['position']
    stats=[]
    parts=[]
    pool=[]
    for rid in meta['train']+meta['val']:
        item=load_case(data(ex),rid)
        x=item['mesh'].coords
        m=item['ar']['body']
        y=item['targets']['displacement'][1:]
        assert torch.isfinite(y).all() and (item['time']-torch.arange(len(y)+1)*.5).abs().max()<.01
        z=(x-avg)/std
        if rid in meta['train']:
            pool.extend((rid,t) for t in range(1,len(y)+1))
            target=(y[:,m].double()/std.double())
            stats.append(dict(id=rid,n=target.numel(),energy=float(target.square().sum()),
                abs_energy=float(y[:,m].double().square().sum()),zmax=float(z.abs().max())))
            continue
        pred=saved[rid]['u_mm']
        assert list(saved[rid]['ticks'])==list(range(2,len(y)//4*2+1,2))
        for part in item['mesh'].node_part.unique():
            mask=item['mesh'].node_part==part
            for i,(u,r) in enumerate(zip(pred,y[3::4],strict=True)):
                parts.append(dict(id=rid,ms=2*i+2,part=int(part),body=int(m[mask].all()),
                    norm_sse=float(((u[mask]-r[mask]).double()/std).square().sum()),
                    **moments(u[mask],r[mask])))
    assert [a['id'] for a in stats]==meta['train']
    scale=unit(stats)
    total=sum(a['n'] for a in stats)
    summary=dict(ex=ex,data=meta['files'][ex+'.pt'],scale=scale,std=std.tolist(),
        rms_mm=(sum(a['abs_energy'] for a in stats)/total)**.5,
        train=len(stats),val=len(meta['val']),pool=len(pool),max_z=max(a['zmax'] for a in stats),
        order={str(seed):schedule(pool,seed,8000) for seed in (41,42)})
    table(R/(ex+'.csv'),parts)
    return summary

if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--development']
    R=OUT/'signal'
    record(R,dict(examples=EX,splits=['train','val'],scale_split='train',source=sha(__file__)))
    torch.set_num_threads(1)
    for ex in EX:
        info=measure(ex)
        dump(R/(ex+'.json'),info)
        print(info,flush=True)
