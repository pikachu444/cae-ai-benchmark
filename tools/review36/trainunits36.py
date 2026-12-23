"""Record RMS in the units of the train-only regression target for each existing domain."""
import math,sys
import torch
from context import V,rd,dump,record,sha,now
from local16 import data
from policy36 import ROOT as D,GEO
from replay36 import C,PC

def target(item,stats,static):
    if static:
        # Solid16.evaluate regresses standardized displacement directly after the corner lift.
        mean,std=stats['u']
        return (item['u'].double()-mean.double())/(std.double()+1e-8)
    # Direct.forward adds the normalized reference position. Only the residual is estimated.
    mask=item['ar']['body']
    assert mask.dtype==torch.bool and mask.any()
    return item['targets']['displacement'][1:,mask].double()/stats['position'][1].double()

def profile(ex,spec,meta):
    assert spec['ex']==ex and spec['model']==GEO
    root=data(ex)
    def load(rid):
        path=root/(rid+'.pt')
        assert sha(path)==meta['files'][path.name]
        return torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    cfg=load(ex)
    assert cfg['train']==meta['train'] and not set(cfg['train'])&set(meta['val'])
    solid=spec['track'] in ('p1_static','p2_phone')
    ss=[]
    count=0
    for rid in cfg['train']:
        field=target(load(rid),cfg['stats'],solid)
        assert field.numel() and torch.isfinite(field).all()
        ss.append(field.square().sum().item())
        count+=field.numel()
    scale=math.sqrt(sum(ss)/count)
    if ex in ('E07','E08','E09','E10'):
        anchor=rd(D/'signal'/(ex+'.json'))
        assert scale==anchor['scale']
    return dict(ex=ex,solid=solid,train_ids=cfg['train'],n=count,scale=scale,data=sha(root/(ex+'.pt')))

def build():
    app=rd(C/'application.json')
    assert sha(C/'application.json')==rd(C/'contract.json')['application']
    out=D/'units'
    record(out,dict(source=sha(__file__),application=sha(C/'application.json'),only='train'))
    torch.set_num_threads(1)
    all_units={}
    for k,s in app['jobs'].items():
        if s['model']!=GEO:continue
        ex=s['ex']
        if ex in app['examples']:
            meta=app['examples'][ex]
        else:
            assert ex in ('E08','E09')
            manifest=(PC if ex=='E08' else C/'claims')/k/'manifest.json'
            assert sha(manifest)==rd(V/'out/review21'/k/'run.json')['manifest']
            meta=rd(manifest)['examples'][ex]
        info=profile(ex,s,meta)
        print(now(),ex,info['scale'],flush=True)
        all_units[ex]=info
    assert len(all_units)==15
    dump(out/'training.json',all_units)

if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--train-statistics']
    build()
