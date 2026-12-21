from context import *
from protocol import *
import torch,random,numpy as np,tarfile
from fit_l2 import CrashDataset,FieldStats,build_model,ratelr,predict
from l2_core import *
torch.set_num_threads(1);torch.manual_seed(777)
r=V/'out/l2_check'
cfg=rd(V/'conf/protocol_v3.json')['base']
record(r,dict(source=sha(V/'src/fit_l2.py'),core=sha(V/'src/l2_core.py'),spec=sha(V/'conf/protocol_v3.json'),trainonly=True,seed=777,torch=torch.__version__,threads=1))
assert indices(torch.tensor([0.,.5,1,1.5,2,2.05]),True)==[4]
assert indices(torch.tensor([0.,.5,1,1.5,2,2.05]))==[1,2,3,4]
assert bodymask(torch.tensor([1,2,3,4,5]),'E03_0100').tolist()==[True,False,False,False,True]
assert ratelr(200,4800,200,1.,cfg)==1 and ratelr(4800,4800,200,1.,cfg)==.05
assert abs(error(torch.ones((4,3,3)),torch.zeros((4,3,3)),torch.tensor([True,False,True]))['rel_pct']-100)<1.e-6
assert len(rows('conf/primary.csv'))==96 and len(rows('conf/pilot_archive.csv'))==30
print(now(),'metric, mask, 2 ms, schedule, ledger passed',flush=True)
for e in ('E01','E02'):
 d=r/e
 d.mkdir()
 t=[a for a in rows('conf/index.csv') if a['run_id'].startswith(e)and a['split']=='train'][:4]
 table(d/'index.csv',t)
 keep={a['example']+'/'+a['run_id']+'.zarr'for a in t}
 with tarfile.open(C/f'data_v1/raw/{e}.tar')as tf:
  tf.extractall(d,members=(m for m in tf if '/'.join(P(m.name).parts[:2])in keep),filter='data')
 ds=CrashDataset(d/'index.csv','train',[e],data_root=d);ds.cache_ram=True
 st=FieldStats.fit(ds)
 c=dict(cfg,model=ar,**preset(e,ar))
 m=build_model(dict(model=ar,model_args={},checkpointing=True),st)
 m.train();rng=random.Random(777)
 cost=ar_step(m,ds,st,c,e,[0,1,2,3],rng,'cpu');cost.backward()
 grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);assert torch.isfinite(cost)and grad>0
 print(now(),e,'AR forward/backward',float(cost.detach()),float(grad),flush=True)
 dd=CrashDataset(d/'index.csv','train',[e],data_root=d,limit=1,seed=1)
 result=assess_l2(m,dd,st,c,predict,device='cpu');assert np.isfinite(result['mean_rel_pct'])
 dump(d/'smoke.json',dict(train_only=[a['run_id']for a in t],grad=float(grad),loss=float(cost.detach()),validation_code_exec=True,params=sum(p.numel()for p in m.parameters())))
 del m,ds,cost
torch.manual_seed(777)
d=V/'out/diagnose'
ds=CrashDataset(d/'E04.csv','train',['E04'],data_root=d,limit=2,seed=1);ds.cache_ram=True;st=FieldStats.fit(ds)
m=build_model(dict(model='crashtral_s',model_args={},checkpointing=True),st)
def hook(l,inputs,x):return torch.cat((x[...,:3],.01*x[...,3:]),-1)
m.motion.rigid.register_forward_hook(hook)
y=assess_l2(m,ds,st,dict(cfg,model='crashtral_s'),predict,device='cpu')
assert math.isfinite(y['mean_rel_pct'])
dump(r/'ok.json',dict(ar=['E01','E02'],direct='E04',train_only=True,metrics=True,ok=True,at=now()))
print(now(),'passed',flush=True)
