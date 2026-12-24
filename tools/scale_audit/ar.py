"""MGN-AR on E08 with the production adapter pieces: does the paper noise (sigma) fit our 2 ms steps? 800 updates, val rollout."""
import sys,json,random,time,os; import torch
from audit import *; from shared16 import Recurrent; from nemo8.reference import future_label
mode=sys.argv[6] if len(sys.argv)>6 else 'clean'
ex,seed,N,th,sig=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); torch.set_num_threads(th)
def load_split(s):
    p=f'/tmp/ar_{ex}_{s}.pt'
    if os.path.exists(p): return torch.load(p,weights_only=False)
    L=[]
    for r in INDEX.values():
        if r['run_id'].startswith(ex) and r['split']==s:
            a=rec(H/f"train_out/{r['run_id']}.npz"); L.append(dict(rid=a['rid'],u=a['u'],g=dict(a['g'],design=a['p'],local=a['local'],rest=a['xyz']/100)))
    torch.save(L,p); return L
tr,va=load_split('train'),load_split('val')
HZ=max(len(a['u'])-1 for a in tr); cp=f'/tmp/ar_{ex}_stats'+(f'_noisy{sig}' if mode=='noisy' else '')+'.pt'; G=torch.Generator().manual_seed(0)
if os.path.exists(cp): cal=torch.load(cp)
else:
    acc={}
    def add(k,x):
        x=x.double(); q=acc.setdefault(k,[0,0,0]); q[0]+=len(x); q[1]=q[1]+x.sum(0); q[2]=q[2]+x.square().sum(0)
    for a in tr:
        for j in range((len(a['u'])-1)//4):
            r=pair(a['g'],a['u'],j)
            if mode=='noisy':  # DeepMind normalisers accumulate the noisy inputs and targets
                from nemo8.autoregressive import noisy_pair
                r['current'],r['future']=noisy_pair(r['current'],r['future'],r['free'],dict(sigma=sig,gamma=.1),torch.randn(r['current'].shape,generator=G)*sig)
            _,m,w=operators(r['reference'],r['current'],r['structural'],.05)
            add('mesh',m); add('world',w); add('velocity',r['current']-r['previous']); add('output',targets(r['previous'],r['current'],r['future'])[r['normal']])
    cal={k:((c[1]/c[0]).float(),((c[2]/c[0]-(c[1]/c[0]).square()).clamp_min(0)+1e-8).sqrt().float()) for k,c in acc.items()}; torch.save(cal,cp)
torch.manual_seed(seed); m=Recurrent(len(tr[0]['g']['design'])+1); m.recipe=dict(m.recipe,sigma=sig)
opt=torch.optim.Adam(m.parameters(),lr=2.5e-5); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=3e-7)
def cond(r,j): return dict(r,design=torch.cat((r['design'],r['design'].new_tensor([future_label(4*(j+1),HZ)]))))
@torch.inference_mode()
def score():
    m.eval(); o={}
    for a in va:
        g=a['g']; st=dict(g,previous=g['before'],current=g['reference']); P=[]
        for j in range((len(a['u'])-1)//4):
            nx,_=m.advance(cond(st,j),cal); d=nx-g['reference']; d[g['moving'],2]=d[g['moving'],2].mean(); st.update(previous=st['current'],current=g['reference']+d); P.append(d*g['scale'])
        T=a['u'][4::4][:,g['body']]; e=(torch.stack(P)[:,g['body']]-T).double(); o[a['rid']]=(100*float((e.square().sum()/T.double().square().sum()).sqrt()),float(e.square().mean().sqrt()))
    m.train(); return o
order=random.Random(seed); pool=[(i,j) for i,a in enumerate(tr) for j in range((len(a['u'])-1)//4)]; t0=time.time(); torch.manual_seed(seed)
for i in range(N):
    if i%len(pool)==0: order.shuffle(pool)
    k,j=pool[i%len(pool)]; a=tr[k]; l=m.training_objective(cond(pair(a['g'],a['u'],j),j),cal,noise=None); opt.zero_grad(set_to_none=True); l.backward(); opt.step(); sch.step()
    if i in (9,49): print('upd',i+1,round(time.time()-t0,1),float(l.detach()),flush=True)
    if (i+1)%(N//2 if N>=4 else 1)==0:
        s=score(); v=[x[0] for x in s.values()]; print(ex,sig,mode,seed,i+1,float(l),'val %',round(sum(v)/len(v),3),'rmse',round(sum(x[1] for x in s.values())/len(s),4),round(time.time()-t0),flush=True)
json.dump(dict(ex=ex,sigma=sig,seed=seed,N=N,val=s),open(f'/home/user/tools/tmax/fits/AR_{ex}_{sig}_{mode}_{seed}_{N}.json','w'))
