from context import *
from armadillo.fields import Norm
from crashbench.data import CrashDataset
import torch
torch.set_num_threads(1)
r=V/'out/armadillo_data';dest=V/'out/armadillo_stats'
if __name__=='__main__':
 assert rd(r/'ready.json')['index']==sha(r/'index.csv')
 record(dest,dict(train_only=True,fields=sha(V/'src/armadillo/fields.py'),index=sha(r/'index.csv'),schema=sha(V/'run/audit_hold/laptop_materials.json')))
 for e in ('E03','E04','E08'):
  d=CrashDataset(r/'index.csv','train',[e],data_root=r)
  norm=Norm.fit(d)
  dump(dest/(e+'.json'),dict(train=[x.run_id for x in d.runs],norm={k:v.tolist()for k,v in vars(norm).items()}))
  print(now(),e,len(d),norm.s.tolist(),flush=True)
