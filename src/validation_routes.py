"""Cache geometry-only maps on the audit train/val subset; no test routing."""
from context import *
from model_deps import root as model_root
from crashtral.armadillo.adapter import prepare
from crashtral.armadillo.config import load
from crashbench.data import CrashDataset
import torch,numpy as np
torch.set_num_threads(1)
r=V/'out/armadillo_data';dest=V/'out/armadillo_routes'
def dataset(e,split):
 assert split in ('train','val')
 ds=CrashDataset(r/'index.csv',split,[e],data_root=r)
 return ds
if __name__=='__main__':
 settings=load()
 cfg=dict(K=settings['patch_size'],index=sha(r/'index.csv'),geometry=sha(model_root('crashtral')/'armadillo/geometry.py'),n_train=4)
 record(dest,cfg)
 for e in ('E03','E04','E08'):
  for split in ('train','val'):
   ds=dataset(e,split)
   for i,a in enumerate(ds.runs):
    if split=='train' and i>=4:break
    t=time.perf_counter();m=ds.sample(i,1).mesh
    f=dest/(m.key+'.pt')
    if not f.exists():
     layout=prepare(m,settings)
     torch.save(layout,f)
    else:layout=torch.load(f,weights_only=True)
    print(a.run_id,split,len(m.shells),len(layout['patch_part']),len(m.pairs),round(time.perf_counter()-t,3),flush=True)
 dump(dest/'ready.json',dict(key=sha(dest/'run.json'),n=len(list(dest.glob('*.pt')))))
