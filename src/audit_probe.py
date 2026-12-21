"""Disposable paired CPU integration check. No checkpoints or dispatch. No test split support."""
from validation_routes import *
from crashtral_adapter import Armadillo
from model_deps import root as model_root
from crashtral.armadillo.fields import Norm,body,augment
from crashtral.armadillo.config import load
from crashtral.armadillo.objective import losses
from crashtral.armadillo.optim import make_optim,update
import random,gc
cfg=rd(V/'conf/protocol_v3.json')
WEIGHTS=load()['loss']
PRESETS={'S':'lite-5M','M':'lite-29M'}
root=V/'out/armadillo_probe'
def loadmap(mesh):
 return torch.load(dest/(mesh.key+'.pt'),map_location='cpu',weights_only=True)
def frame(ds,i,last):
 ts=ds.times(i);ids=torch.where((ts>0)&((ts*2-(ts*2).round()).abs()<.02))[0]
 return int(ids[-1]if last else ids[(len(ids)-1)//2])
@torch.inference_mode()
def validate(m,ds,st):
 m.eval();res=[]
 for i,a in enumerate(ds.runs):
  sse=den=0.;ids=[];comp=[]
  for last in (False,True):
   j=frame(ds,i,last);q=ds.sample(i,j);route=loadmap(q.mesh)
   p=m(q,st,route);y=q.targets['displacement'];z=st.physical(p,q.time)['displacement']
   mask=body(q.mesh,st.config);sse+=float((z[mask]-y[mask]).double().square().sum());den+=float(y[mask].double().square().sum())
   ids.append(float(q.time));comp.append([float(f)for f in losses(q,p,st,route)[1].values()])
  res.append(dict(case=a.run_id,rel_pct=100*(sse/den)**.5,times=ids,terms=comp))
 return res
def check(e,size,mode):
 f=root/(e+'_'+size+'_'+mode)
 if (f/'result.json').exists():return rd(f/'result.json')
 torch.manual_seed(41);rng=random.Random(41);start=time.monotonic()
 ds=dataset(e,'train');val=dataset(e,'val');norm=V/f'out/armadillo_stats/{e}.json'
 settings=load(PRESETS[size])
 d=rd(norm);st=Norm(config=settings,**{k:torch.tensor(v)for k,v in d['norm'].items()})
 assert set(d['train'])=={a.run_id for a in ds.runs} and not set(d['train'])&{a.run_id for a in val.runs}
 weights=WEIGHTS if mode=='five' else dict(WEIGHTS,edge=0.,residual=0.)
 record(f,dict(ex=e,size=size,mode=mode,seed=41,designs=[a.run_id for a in ds.runs[:4]],stats=sha(norm),weights=weights,protocol=sha('conf/protocol_v3.json'),lr=.0003,optimizer_steps=2,batch=4,device='cpu',torch=torch.__version__,augmentation=settings['augment'],validation='mid and last regular time on all validation cases',route=sha(dest/'run.json')))
 m=Armadillo(settings);opt=make_optim(m,settings)
 costs=[]
 for step in (1,2):
  m.train();avg=0.
  for i in range(4):
   q=ds.sample(i,frame(ds,i,(i+step)%2==0));route=loadmap(q.mesh)
   t,rot=augment(q,rng,e,settings);p=m(t,st,route,rot)
   v,terms=losses(t,p,st,route,rot,weights);(v/4).backward();avg+=float(v.detach())/4
  norm=update(m,opt,step,40000)
  costs.append(dict(step=step,cost=avg,grad=norm));print(now(),e,size,mode,step,norm,flush=True)
 res=validate(m,val,st);assert len(res)==len(val)
 a=dict(ex=e,size=size,mode=mode,train=costs,val=len(val),rel_pct=float(np.mean([q['rel_pct']for q in res])),cases=res,seconds=time.monotonic()-start,params=sum(p.numel()for p in m.parameters()))
 dump(f/'result.json',a);print(now(),e,size,mode,a['rel_pct'],a['seconds'],flush=True);return a
def smoke():
 assert rd(dest/'run.json')['config']['geometry']==sha(model_root('crashtral')/'armadillo/geometry.py')
 assert rd(V/'out/armadillo_stats/run.json')['config']['fields']==sha(model_root('crashtral')/'armadillo/fields.py')
 assert rd(r/'ready.json')['index']==sha(r/'index.csv') and all(q['split'] in ('train','val')for q in rows(r/'index.csv'))
 old_names={'disp':'displacement','res':'residual','vm':'von_mises','ps':'plastic_strain'}
 assert cfg['hold'] is True and {old_names.get(k,k):v for k,v in cfg['crashtral']['loss'].items()}==WEIGHTS
 assert not torch.cuda.is_available()
 if not root.exists():record(root,dict(selection='no main training, no checkpoints',git=commit(),frames_per_val=2,arms=['three','five'],split=sha(r/'index.csv')))
 comparisons=[]
 for size in ('S','M'):
  for e in ('E03','E04','E08'):
   a=check(e,size,'three');gc.collect()
   b=check(e,size,'five');gc.collect()
   assert [(t['case'],t['times'])for t in a['cases']]==[(t['case'],t['times'])for t in b['cases']]
   comparisons.append(dict(ex=e,size=size,designs=b['val'],three=a['rel_pct'],five=b['rel_pct'],delta_pp=b['rel_pct']-a['rel_pct'],test_read=0,eligible=False))
   table(root/'comparison.csv',comparisons)
   (V/'out/status37.md').write_text(f"- Crashtral 감사용 CPU 대조 {len(comparisons)}/6. 각각 2회 미니배치 갱신과 검증 설계의 중간·마지막 정규 시점만 사용했습니다. 시험을 열지 않았으며 성능 순위나 수렴 판정에 사용하지 않습니다.")
 dump(root/'checked.json',dict(count=len(comparisons),sha=sha(root/'comparison.csv'),release=False))
if __name__=='__main__':smoke()
