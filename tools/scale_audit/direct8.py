"""Direct models on the E8 chip: per-axis displacement std (production) vs one scalar std, and learning-rate factor."""
import sys,json,time; import numpy as np, torch; from pathlib import Path
from pack import *; import solid16; from solid10 import adj; from nemo8.reference import standard,relative; from pack10 import Sums; from grid9 import train_bounds
name,mode,N,fac=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); torch.set_num_threads(1); R=Path('/tmp/chip')
rate={'transolver':1e-4,'meshgraphnet':8e-4,'geotransolver':5e-5,'figconvunet':6.4e-3}[name]*fac
D=R/f'{name}_{mode}'; D.mkdir(exist_ok=True); d=torch.load(R/'E8.pt',weights_only=True); su=Sums(); xs=[]
for r in d['train']+d['val']:
    p=D/(r+'.pt'); p.exists() or p.symlink_to(R/(r+'.pt'))
for r in d['train']:
    a=torch.load(R/(r+'.pt'),weights_only=True); x=standard(a['mesh']['coords'],d['stats']['position']); xs.append(x); su.add('edge',relative(x,adj(a['route']['edge_pairs'],len(x))))
d['stats']['edge']=su.get('edge'); d['bounds']=train_bounds(xs,'train'); m,s=d['stats']['u']
if mode=='scalar': d['stats']['u']=(m,torch.full_like(s,float(s.square().mean().sqrt())))
torch.save(d,D/'E8.pt'); m=solid16.Solid16(D,dict(model=name,ex='E8',role='main',updates=8000,batch=1,seed=41,rate=rate),'cpu'); m.total=N
m.schedules=[torch.optim.lr_scheduler.CosineAnnealingLR(o,N,eta_min=3e-7) for o in m.opts]; t0=time.time(); print(name,mode,rate,'u sd',[round(float(v),5) for v in s],flush=True)
for i in range(1,N+1):
    l=m.update(i)
    if i in(5,50): print(i,round(l,3),round(time.time()-t0,1),flush=True)
v=m.validation(lambda:None); print(name,mode,fac,N,'val %',round(np.mean([r['rel_pct'] for r in v]),3),'rmse um',round(1000*np.mean([r['rmse_mm'] for r in v]),3),round(time.time()-t0),flush=True)
json.dump(v,open(f'fits/chipd_{name}_{mode}_{fac}_{N}.json','w'))
