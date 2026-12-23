"""Dry CPU only. Compare frozen sample streams and initialization without a training update."""
from context import sha,dump,now,rd,V,commit
import torch,sys
from local16 import data
from injection29 import signature
from shell16 import Shell16
from method29 import bind
from unit36 import initialize
from policy36 import ROOT as D, TASKS, key

class Root:
    def __init__(self,ex):
        self.ex=ex
    def __truediv__(self,sub):
        assert sub=='cases'
        return data(self.ex)

def dry():
    torch.set_num_threads(1)
    rows={}
    for ex,seed,arm in TASKS:
        k=key(ex,seed,arm)
        path=D/'gpu'/k/'manifest.json'
        assert sha(path)==rd(D/'prepared.json')['tasks'][k]
        pkg=rd(path)
        meta=pkg['examples'][ex]
        ref=pkg['experiment']['reference']
        t,info=initialize(Root(ex),pkg,pkg['jobs'][k],'cpu')
        assert t.samples==0 and t.labels==1
        if seed==41:
            original=Shell16(data(ex),ref,'cpu',meta['geometry'])
            bind(original,ref,pkg,meta)
            assert info['initial']==signature(original.model)
            assert t.pool==original.pool and t.order.getstate()==original.order.getstate()
            rid=meta['train'][0]
            for name,val in t.inputs(t.case(rid)).items():
                assert torch.equal(val,original.inputs(original.case(rid))[name])
            assert t.schedules[0].state_dict()==original.schedules[0].state_dict()
        elif arm=='rms':
            base=rows[key(ex,seed,'original')]
            assert info['initial']==base['initial'] and info['order']==base['order']
        rows[k]=info
        print(k,info['initial'][:8],info['order'][:8],info['scale'],flush=True)
    dump(D/'dry.json',dict(at=now(),code=commit(),source=sha(__file__),checks=rows))

if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--dry']
    dry()
