"""All new runs train with a locked per-model rate. No test or optimizer step during selection of hyperparameters."""
from crashbench.train.batching import Batch,training_loss
from crashbench.train.losses import initial_state,advance
import torch,numpy as np,math,time
def indices(times,ar=False):
 # Exclude the near-duplicate terminal .05 ms point, not a normal end frame.
 t=times.cpu().numpy();assert t[0]==0 and np.all(np.diff(t)>0)
 n=len(t)-(int(t[-1]-t[-2]<.055) if len(t)>1 else 0)
 v=list(range(4 if ar else 1,n,4 if ar else 1))
 if ar:v=[i for i in v if abs(t[i]-i*.5)<.01]
 assert v
 return v
def bodymask(parts,case):
 x=parts!=2
 if case.startswith('E03_'):x=x & (parts!=3) & (parts!=4)
 assert x.any() and (~x).any()
 return x
def error(y,p,mask):
 y=y[:,mask].double();err=p[:,mask].double()-y
 n=err.numel();sse=float((err**2).sum());den=float((y**2).sum())
 assert den>0 and math.isfinite(sse)
 return dict(rel_pct=100*math.sqrt(sse/den),sse=sse,n=n,rmse_mm=math.sqrt(sse/n))
def ar_step(m,ds,st,c,e,ids,rng,device):
 samples=[]
 for i in ids:
  ix=[0]+indices(ds.times(i),True);assert len(ix)>=3
  start=rng.randrange(len(ix)-2)
  a=ix[max(start-1,0):start+3]
  w=ds.sample(i,a).to(device)
  samples.append((i,w,1 if start==0 else 2))
 cfg=dict(model='meshgraphnet_ar',rollout_steps=2,ar_noise_std=c['ar_noise_std'],ar_pushforward=c['ar_pushforward'],weights=dict(zip(['displacement','von_mises','plastic_strain'],c['weights'])))
 assert cfg['ar_pushforward']==(e in ('E01','E02')) and cfg['ar_noise_std']==(.01 if cfg['ar_pushforward'] else 0.)
 return training_loss(m,Batch(samples),st,cfg)
@torch.inference_mode()
def assess_l2(m,ds,st,c,predict,d=None,device='cuda'):
 m.eval();scores=[];sse=0.;num=0;elapsed=0.
 ar=c['model']=='meshgraphnet_ar'
 def clock():
  if str(device).startswith('cuda'):torch.cuda.synchronize()
  return time.perf_counter()
 for i,a in enumerate(ds.runs):
  ts=ds.times(i);ix=indices(ts,ar);pred=[];obs=[];one=[]
  ref=ds.sample(i,0).to(device);mask=bodymask(ref.mesh.node_part,a.run_id)
  if ar:
   state=prev=initial_state(ref,st);t0=ref.time
   for j in ix:
    sample=ds.sample(i,j).to(device);t=sample.time;dt=t-t0
    assert abs(float(dt)-2.)<.01
    start=clock()
    state=advance(m,ref.mesh,ref.params,t,state,dt)
    pred.append(st.physical(state)['displacement'][None]);elapsed+=clock()-start
    if d:
     teacher=advance(m,ref.mesh,ref.params,t,prev,dt)
     one.append(st.physical(teacher)['displacement'][None])
     tar=st.normalize(sample.targets);prev=dict(tar,velocity=(tar['displacement']-prev['displacement'])/dt)
    t0=t;obs.append(sample.targets['displacement'][None])
  else:
   for start in range(0,len(ix),c['batch']):
    xs=[ds.sample(i,j).to(device)for j in ix[start:start+c['batch']]]
    tick=clock();ps=predict(m,xs,st);pred.append(torch.stack([st.physical(p)['displacement']for p in ps]));elapsed+=clock()-tick
    obs.append(torch.stack([s.targets['displacement']for s in xs]))
  y=torch.cat(obs);p=torch.cat(pred)
  result=dict(id=a.run_id,**error(y,p,mask));sse+=result['sse'];num+=result['n']
  if d:
   times=ts[ix].cpu().numpy();b=mask.cpu().numpy();coord=ref.mesh.coords.cpu().numpy()
   ids=np.flatnonzero(b);probe=ids[np.linalg.norm(coord[b]-(coord[b].max(0)+coord[b].min(0))*.5,axis=1).argmin()]
   yy,pp=y.cpu().numpy(),p.cpu().numpy()
   result['probe_node0']=int(probe)
   for k,u in [('fe',yy),('pred',pp)]:
    peak=np.linalg.norm(u[:,b],axis=2).max(1);j=peak.argmax()
    result[k]=dict(peak_mm=float(peak[j]),time_ms=float(times[j]),probe_z_mm=float(u[-1,probe,2]),neg_z_mm=float(-u[:,b,2].min()))
   extra={}
   if ar:
    z=torch.cat(one);result['one_step']=error(y,z,mask);extra['one_mm']=z.cpu().numpy()
   np.savez_compressed(d/(a.run_id+'.npz'),times_ms=times,pred_mm=pp,body=b,**extra)
  scores.append(result)
 return dict(cases=scores,mean_rel_pct=float(np.mean([q['rel_pct']for q in scores])),mean_mm=float(np.mean([q['rmse_mm']for q in scores])),pooled_mm=math.sqrt(sse/num),inference_s=elapsed)

