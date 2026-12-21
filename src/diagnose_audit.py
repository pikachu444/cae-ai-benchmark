from context import *
import tarfile,torch,numpy as np
from crashbench.data import CrashDataset,FieldStats
from crashbench.train.common import build_model
torch.set_num_threads(1)
x=V/'out/diagnose_audit';idx=C/'data_v1/raw/index.csv';rr=[]
if not (x/'run.json').exists():record(x,dict(seed=42,control='initial weights from v1 config and checkpoint stats, frozen seed, no training',samples='8 train cases x mid/end',index=sha(idx),archive='632aeea7'))
for e in ['E03','E07','E09','E01','E02','E05','E06','E10']:
 f=C/f'data_v1/raw/{e}.tar'
 t=rows(idx);sub=[r for r in t if r['run_id'].startswith(e)and r['split']=='train'][:8]
 if not (x/(e+'.csv')).exists():
  with tarfile.open(f)as tar:
   tar.extractall(x, members=(p for p in tar if any(r['run_id']+'.zarr' in p.name for r in sub)),filter='data')
  table(x/(e+'.csv'),sub)
 ds=CrashDataset(x/(e+'.csv'),'train',[e],data_root=x)
 assert len(ds)==8
 samples=[ds.sample(i,j)for i in range(len(ds))for j in [len(ds.times(i))//2,len(ds.times(i))-1]]
 digest=sha(f)
 for a in rows(REP/'dynamic_verified.csv'):
  if a['example']!=e or not a['model'].startswith('crashtral'):continue
  r=rd(source(a)/'run.json')
  z=torch.load(source(a)/'model.pt',map_location='cpu',weights_only=True)
  st=FieldStats(**z['stats']);torch.manual_seed(42);m=build_model(z['config'],st);m.eval()
  with torch.inference_mode():
   for label,k in [('raw',1.),('rot1pct',.01),('no_rot',0.)]:
    if k<1:
     l=m.motion.rigid[-1]
     l.weight[3:].mul_(k);l.bias[3:].mul_(k)
    v=[]
    for q in samples:
     y=st.normalize(q.targets);p=m(q.mesh,q.params,q.time)
     err=(p['displacement']-y['displacement']).square()
     v.append([*(err.mean(0).tolist()),*[float((p[k]-y[k]).square().mean())for k in ('von_mises','plastic_strain')],float((err*st.std['displacement']**2)[(~torch.isin(q.mesh.node_part,torch.tensor([2,3,4] if e=='E03' else [2])))].mean().sqrt())])
    a1,b,c,d,j,body=np.mean(v,axis=0)
    rr.append(dict(example=e,model=a['model'],control=label,weighted=(a1+b+c)/3+d+j,x=a1,y=b,z=c,vm=d,pe=j,body_rmse_mm=body,prev_steps=r['steps'],lr=r['lr'],best_epoch=r['best_epoch'],stats_model=sha(source(a)/'model.pt'),data_sha=digest))
    table(x/'controls.csv',rr);print(e,a['model'],label,np.round([rr[-1]['weighted'],a1,b,c,body],4),flush=True)

