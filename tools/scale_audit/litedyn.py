"""Crashtral lite-5M on a crash example, displacement only: fixed input constants vs constants from the training meshes."""
import sys,json,time,random,os; from pathlib import Path; import numpy as np, torch
import pack; from pack import *; import shared16
ex,mode,N,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); torch.set_num_threads(1)
from armadillo.fields import augment,Norm; from armadillo.optim import make_optim; from armadillo.trial import step_batch; from dynamic10 import frame,move
def rec(path):
    z=np.load(path); rid=Path(path).stem; xyz=torch.tensor(z['xyz']); sh=torch.tensor(z['shells']).long(); part=torch.tensor(z['part']).long(); th=torch.tensor(z['thickness'])
    mat=torch.ones(len(sh),dtype=torch.long); mat[torch.isin(part,torch.tensor(z['rigid']).long())]=3; np_=torch.zeros(len(xyz),dtype=torch.long); np_[sh]=part[:,None]
    prs=torch.tensor(z['pairs']).long() if 'pairs' in z else torch.zeros((0,2),dtype=torch.long); m=Mesh(xyz,sh,part,th,np_,mat,prs,part.unique(),rid)
    b=body(m,CFG); mv=(np_==2)&~b; fx=~(mv|b); fx[torch.tensor(z['fixed']).long()]=True; free=(~fx)[:,None].expand(-1,3).clone(); free[mv,:2]=False
    kind=torch.zeros_like(np_); kind[fx]=1; kind[mv]=2; t=torch.tensor(z['t']); r=INDEX[rid]; keep=torch.where(regular_frames(t,CFG))[0].tolist()
    if ex=='E02' and 'wall_ke_stop' in r['tags']: keep=[i for i in keep if float(t[i])<=float(r['t_ke_1pct'])+1e-4]
    u=torch.tensor(z['u'][[0]+keep]); u=u-u[:1]
    a=attach(dict(mesh=m,params=params(json.loads(str(z['params']))),thickness=nodal(sh,th,len(xyz)),route=prepare(m,CFG),ar=dict(type=kind,free=free,body=b)),ex,None)
    from armadillo.adapter import deformable_route; ne=len(sh); return dict(rid=rid,mesh=m,params=a['params'],route=deformable_route(m,a['route'],CFG),time=torch.arange(len(u))*.5,targets=dict(displacement=u),b=b)
S={s:[rec(f'train_out/{r["run_id"]}.npz') for r in INDEX.values() if r['run_id'].startswith(ex) and r['split']==s] for s in('train','val')}; tr,va=S['train'],S['val']
X=torch.stack([a['params'] for a in tr]).double(); vary=X.amax(0)-X.amin(0)>1e-5; mu=X.mean(0); sd=(X.var(0,correction=0)+1e-8).sqrt()
for a in tr+va: a['params']=torch.where(vary,(a['params'].double()-mu)/(sd+1e-8),0.).float()
T=max(len(a['time']) for a in tr); M=torch.zeros(T,3); C=torch.zeros(T)
for j in range(T):
    v=torch.cat([a['targets']['displacement'][j][a['b']] for a in tr if len(a['time'])>j]).double(); M[j]=v.mean(0); C[j]=((v-v.mean(0)).square().sum(1).mean()/3).clamp_min(1e-16).sqrt()
P=[a['mesh'].coords[a['b']] for a in tr]; ps=float(np.sqrt(np.mean([float((p-p.mean(0)).square().mean()) for p in P]))); e=mesh_edges(tr[0]['mesh'].shells,len(tr[0]['mesh'].coords)); x=tr[0]['mesh'].coords; h=float((x[e[0]]-x[e[1]]).norm(dim=1).median())
cfg=load('lite-5M'); cfg.update(design_vector=True,conditioning=list(vector_names(ex)),displacement_only=True); cfg['loss'].update(von_mises=0.,plastic_strain=0.); cfg['muon_lr']*=6e-4/cfg['optimizer']['adamw_lr']; cfg['optimizer']['adamw_lr']=6e-4
if mode=='fit':
    cfg.update(position_scale_mm=ps,element_scale_mm=h,rope_wavelength_mm=[2*h,512*h])
    src=Path(shared16.__file__).read_text(); assert src.count('mesh.coords / 100, local')==1; ns=dict(__name__='shared16_fit'); exec(compile(src.replace('mesh.coords / 100, local',f'mesh.coords / {ps}, local'),'s16','exec'),ns); SC=ns['SharedCrash']
else: SC=shared16.SharedCrash
torch.manual_seed(seed); norm=Norm(M,C,torch.tensor([0.,1.]),torch.tensor([0.,1.]),cfg); model=SC(cfg); opts=make_optim(model,cfg); order=random.Random(seed); aug=random.Random(seed+100); pool=[(i,j) for i,a in enumerate(tr) for j in range(1,len(a['time']))]; t0=time.time()
print(ex,mode,seed,'position',round(ps,1),'edge',round(h,2),len(tr),len(va),flush=True)
@torch.inference_mode()
def score():
    model.eval(); o={}
    for a in va:
        E=0.;R=0.;n=0
        for j in range(4,len(a['time']),4):
            q=frame(a,j); p=norm.physical(model(q,norm,a['route']),q.time)['displacement'][a['b']]; t=a['targets']['displacement'][j][a['b']]; E+=float((p-t).double().square().sum()); R+=float(t.double().square().sum()); n+=t.numel()
        o[a['rid']]=(100*(E/R)**.5,(E/n)**.5)
    return o
for i in range(1,N+1):
    k=(i-1)%len(pool)
    if k==0: order.shuffle(pool)
    a=tr[pool[k][0]]; s,rot=augment(frame(a,pool[k][1]),aug,ex,cfg); l=step_batch(model,opts,[(s,a['route'],rot)],norm,cfg['loss'],i,N)['loss']
    if i in(5,20,100): print(i,round(l,3),round(time.time()-t0,1),flush=True)
    if i%(N//2)==0:
        v=score(); print(ex,mode,seed,i,'val %',round(np.mean([x[0] for x in v.values()]),3),'rmse',round(np.mean([x[1] for x in v.values()]),4),round(time.time()-t0),flush=True)
json.dump(dict(ex=ex,mode=mode,seed=seed,N=N,position=ps,edge=h,val=v),open(f'fits/lite_{ex}_{mode}_{seed}_{N}.json','w'))
