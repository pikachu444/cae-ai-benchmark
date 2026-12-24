from metrics import *
import torch,copy
from torch import nn
torch.set_num_threads(1)
dest=P('results/09');dest.mkdir(exist_ok=False)
rows=list(csv.DictReader(open('../systems_v2/work/09_designs.csv',encoding='utf-8-sig')))
labels=['P%02d'%int(r['pair'])+r['layout']for r in rows]
x=np.array([[float(r[k])for k in ('pad_spacing_mm','reference_rail_width_mm','thickness_mm')]+[1 if r['layout']=='A'else -1]for r in rows])
x=(x-[100,4.,2.,0.])/[6,.65,.4,1.]
splits=np.array([r['proposed_role']for r in rows])
tr,va,te=[np.where(splits==k)[0]for k in ['train','validation','test']]
assert len(tr)==42 and len(va)==len(te)==6 and all(splits[i]==splits[i+1]for i in range(0,54,2))
assert len(set(map(tuple,x)))==54
def field(i):
 d=P('phone')/(labels[i]+'_L4_H30');r=load(d/'summary.json')
 assert r['tag']==d.name and abs(r['rfZ_N']-4)<.005
 return np.load(d/'sensor.npy').ravel()
def get(ii):return np.stack([field(i)for i in ii])
dist=((x[tr,None,:3]-x[None,te,:3])**2).sum(-1).min(1)
order=tr[np.argsort(dist,kind='stable')].reshape(-1,2)
assert np.all(order[:,1]==order[:,0]+1)
sets={'far':order[-12:].ravel(),'near':order[:12].ravel(),'all':tr}
# Split and coverage defined from inputs only. Validation is reserved for early selection.
write(dest/'groups.json',{k:[labels[i]for i in v]for k,v in dict(sets,validation=va,test=te).items()})
def kernel(a,b,l):return np.exp(-.5*((a[:,None]-b[None])**2).sum(-1)/l**2)
def avg(y,p):return np.mean([rel(a,b)for a,b in zip(y,p)]).item()
def fit(ii,name):
 y=get(ii);yv=get(va);x0=x[ii]
 t=clock();mu=y.mean(0);c=y-mu
 ev,u=np.linalg.eigh(c@c.T);s=ev>1e-11*ev.max()
 basis=(u[:,s]/np.sqrt(ev[s])).T@c;coef=c@basis.T
 scale=np.std(coef);t0=clock()-t
 t=clock();best=1e9
 for l in [.6,1.,1.6,2.5,4,8]:
  for reg in [1e-6,1e-4,.01]:
   w=np.linalg.solve(kernel(x0,x0,l)+reg*np.eye(len(y)),coef)
   loss=avg(yv,mu+kernel(x[va],x0,l)@w@basis)
   if loss<best:best=loss;W=w;params=(l,reg)
 tk=clock()-t+t0
 t=clock();torch.manual_seed(20261220)
 net=nn.Sequential(nn.Linear(4,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,len(basis)))
 X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(coef/scale,dtype=torch.float32)
 opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.0005)
 bl=1.e9
 for ep in range(1,801):
  opt.zero_grad();L=(net(X[ii])-Y).square().mean();L.backward();opt.step()
  if ep%10==0:
   with torch.no_grad():v=avg(yv,mu+net(X[va]).numpy()*scale@basis)
   if v<bl:bl=v;state=copy.deepcopy(net.state_dict());epoch=ep
 tn=clock()-t+t0;net.load_state_dict(state);net.eval()
 torch.save(state,dest/(name+'.pt'))
 np.savez_compressed(dest/(name+'.npz'),mu=mu,W=W,basis=basis,scale=scale,x0=x0,hyper=params)
 with torch.no_grad():
  predictions={}
  for alg,fn,cost,vl,settings in [('KRR',lambda i:mu+kernel(x[i:i+1],x0,params[0])@W@basis,tk,best,params),('MLP',lambda i:mu+net(X[i:i+1]).numpy()*scale@basis,tn,bl,epoch),('Mean',lambda i:mu,0.,avg(yv,np.tile(mu,(len(va),1))),None)]:
   preds=[]
   for i in te:preds.append(fn(i).reshape(37,17,3))
   tm=[]
   for _ in range(20):
    for i in te:t=clock();fn(i);tm.append((clock()-t)*1.e3)
   predictions[alg]=(np.array(preds),dict(train_s=cost,infer_ms=float(np.median(tm)),validation=vl,settings=settings))
 return predictions
models={k:fit(ii,k)for k,ii in sets.items()}
truth=get(te).reshape(-1,37,17,3)
results={};preds={}
for k,md in models.items():
 for alg,(p,cost) in md.items():
  name=k+'_'+alg;rr=[]
  for i,a,b in zip(te,truth,p):
   peak=lambda y:float(np.max(np.abs(y[:,:,2])))
   rr.append(dict(case=labels[i],**scores(a,b),peak_mm=peak(a),pred_peak_mm=peak(b),peak_abs_mm=abs(peak(a)-peak(b)),center_z_error_mm=float(b[18,8,2]-a[18,8,2])))
  rank=sum(bool((r['peak_mm']-s['peak_mm'])*(r['pred_peak_mm']-s['pred_peak_mm'])>0)for r,s in zip(rr[::2],rr[1::2]))
  results[name]=dict(**cost,rank=rank,mean=summary(rr),records=rr)
  preds[name]=p
  print(name,round(summary(rr)['relL2'],5),rank,round(cost['train_s'],2),flush=True)
write(dest/'metrics.json',results)
np.savez_compressed(dest/'test.npz',labels=np.array(labels)[te],truth=truth,**preds)
