from context import *
import traceback,torch
from fit import CrashDataset,FieldStats,build_model,predict
torch.set_num_threads(1)
x=V/'out/diagnose';res=V/'out/neuralcheck'
cfg=rd(V/'conf/fit.json');cfg['devices']={'K'+str(i):[e+':'+m for m in ['transolver','geotransolver','figconvunet']]for i,e in enumerate(['E04','E08'])}
if not(res/'run.json').exists():record(res,cfg)
for jobs in cfg['devices'].values():
 e=jobs[0][:3];ds=CrashDataset(x/(e+'.csv'),'train',[e],data_root=x,limit=4,seed=1);ds.cache_ram=True
 st=FieldStats.fit(ds);samples=[ds.sample(i,1)for i in range(4)]
 for job in jobs:
  path=res/(job.replace(':','_')+'.json')
  if path.exists():continue
  try:
   name=job.split(':')[-1];print(now(),e,name,'forward/backward',flush=True)
   torch.manual_seed(412);m=build_model(dict(model=name,model_args={},checkpointing=True),st)
   p=predict(m,samples,st)
   cost=sum((a['displacement']-st.normalize(b.targets)['displacement']).square().mean() for a,b in zip(p,samples,strict=True))/len(samples)
   assert torch.isfinite(cost);cost.backward()
   assert all(torch.isfinite(a.grad).all()for a in m.parameters()if a.grad is not None)
   dump(path,dict(loss=cost.detach().item(),params=sum(a.numel()for a in m.parameters()),at=now(),commit=commit(),src=sha(V/'src/fit.py')))
   del m,p,cost
  except Exception:traceback.print_exc()

