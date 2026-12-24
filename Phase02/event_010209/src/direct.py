from metrics import *
dest=P('results/direct');
cases={};results={}
def flags(x):
 return np.array([(float(x['velocity'])-10)/2,(float(x['gauge'])-1)/.08,x['design']],float)
def features(x):
 v,g,d=x.T
 return np.stack([v,g,d,v*g,v*v,g*g],1)
def weight(x,xq,l,r):
 if l>0:
  K=lambda a,b:np.exp(-.5*(((a[:,None]-b[None])**2).sum(-1)/l**2))
 else:K=lambda a,b:features(a)@features(b).T
 w=np.linalg.solve(K(x,x)+np.eye(len(x))*r,K(x,xq)).T
 return w+(1-w.sum(1,keepdims=True))/len(x)
def valweights(x,xv,xt,y,yv):
 best=np.inf
 for l in [-1,.75,1.5,3.,6.]:
  for r in [1.e-5,.01,.2]:
   w=weight(x,xv[None],l,r)
   v=rel(yv,(w@y.reshape(len(x),-1)).reshape(yv.shape))
   if v<best:best=v;choice=(l,r)
 return weight(x,xt[None],*choice).ravel(),dict(val=best,params=choice)
def ar_fit(y,x,xv,yv):
 # Build the POD on training frames. Every trajectory has its own end.
 F=np.concatenate([u.reshape(len(u),-1)for u in y])
 vals,vec=np.linalg.eigh(F@F.T); ix=vals>vals.max()*1.e-9
 B=(vec[:,ix]/np.sqrt(vals[ix])).T@F;scale=np.sqrt(vals.max())/10
 traj=[u.reshape(len(u),-1)@B.T/scale for u in y]
 features=[];changes=[]
 for z,u in zip(x,traj):
  for j in range(len(u)-1):
   features.append(phi(z,u[j],j));changes.append(u[j+1]-u[j])
 Z=np.stack(features);D=np.stack(changes)
 best=1.e99
 for reg in [.0001,.001,.01,.1,1.,10.]:
  W=np.linalg.solve(Z.T@Z+reg*np.eye(Z.shape[1]),Z.T@D)
  m=dict(W=W,B=B,scale=scale)
  v=rel(yv,ar_apply(m,xv,len(yv)))
  if v<best:best=v;chosen=reg;model=m
 return model,dict(val=best,reg=chosen,basis=int(ix.sum()))
def phi(x,u,j):
 t=j*.5/32.
 return np.r_[1.,x,t,t*t,x*t,u]
def ar_apply(model,x,nt,y=None):
 B=model['B'];scale=model['scale'];W=model['W']
 last=np.zeros(len(B));out=[last]
 if y is not None:ref=y.reshape(nt,-1)@B.T/scale
 for j in range(nt-1):
  if y is not None:last=ref[j]
  last=last+phi(x,last,j)@W
  out.append(last)
 return (np.array(out)@B*scale).reshape(nt,-1,3)
def force_data(key):
 d=load(P('dyn')/key/'qc.json')
 a=np.concatenate([np.load(P(z)/key/'hist.npy')for z in d['parts'].split('/')])
 t=a[:,0];f=a[:,3]*d['m_kg']
 assert abs(f.max()-d['peak_kN'])<1.e-5
 j0=np.where(t<=6.05)[0];j1=np.where(t>6.05)[0]
 early=j0[f[j0].argmax()];late=j1[f[j1].argmax()]
 jj=a[:,1].argmin()
 assert -a[jj,1]>30.
 w=np.interp(30.,-a[:jj+1,1],a[:jj+1,7])
 r=np.array([f[early],t[early],f[late],t[late],-a[jj,1],w,d['tmax_mm']])
 return t,f,r
def phases(z):
 j=0 if z[0]>=z[2]else 2
 return dict(peak_kN=float(z[j]),peak_ms=float(z[j+1]),early_kN=float(z[0]),early_ms=float(z[1]),late_kN=float(z[2]),late_ms=float(z[3]),travel_mm=float(z[4]),IE30_J=float(z[5]),tmax_mm=float(z[6]))
def phase_fit(xs,xt,ys):
 # Positive normalized weights for time and magnitude avoid predicting a peak outside its fitted interval.
 x=xs[:5];xv=xs[5];out=np.zeros(ys.shape[1]);weights=[];hp=[]
 for ids in [[0,1],[2,3],[4,5,6]]:
  target=ys[:5,ids];label=ys[5,ids]
  scale=np.maximum(np.mean(abs(target),axis=0),.001)
  def nw(q,l):
   p=-.5*np.sum((x-q)**2,axis=1)/l**2
   p=np.exp(p-p.max())
   return p/p.sum()
  best=1.e9
  for l in [.3,.6,1.,1.5,2.5,4.,8.]:
   err=norm((nw(xv,l)@target-label)/scale)
   if err<best:best=err;sel=l
  w=nw(xt,sel);weights.append(w);hp.append(sel);out[ids]=w@target
 return out,np.stack(weights),hp
def fit_case(tag):
 n=common_n(tag[1:3]);keys=[tag+str(i)for i in range(7)]
 meta=[load(P('dyn')/k/(k+'.json'))for k in keys]
 X=np.stack([flags(m['params'])for m in meta])
 assert len(np.unique(X,axis=0))==7
 xs=X[:5];xv=X[5];xt=X[6]
 def read(k):
  d=np.load(P('dyn')/k/'samples.npz')
  return d['u'][:,:n].astype(float),d['xyz'][:n]
 y=[];xyz=None
 for k in keys[:6]:
  u,xx=read(k);y.append(u)
  if xyz is None:xyz=xx
  assert np.allclose(xyz,xx)
 ntrain=min(len(v)for v in y[:5]);nv=min(len(y[5]),ntrain)
 t=clock();w,detail=valweights(xs,xv,xt,np.stack([z[:nv] for z in y[:5]]),y[5][:nv]);detail['train_s']=clock()-t
 t=clock();model,ar=ar_fit(y[:5],xs,xv,y[5][:nv]);ar['train_s']=clock()-t
 force=[force_data(k)for k in keys[:6]]
 ymax=np.stack([q[2]for q in force])
 t=clock();qest,wstage,hparams=phase_fit(X[:6],xt,ymax);phase_s=clock()-t
 # Independently fit the waveform over the physically shared training span.
 timegrid=np.arange(0,min(q[0][-1]for q in force),.00025)
 H=np.stack([np.interp(timegrid,v[0],v[1])for v in force])
 t=clock();wf,curve=valweights(xs,xv,xt,H[:5],H[5]);curve['train_s']=clock()-t
 t=clock();fc=wf@H[:5];curve['infer_ms']=(clock()-t)*1.e3
 # No target from pair 6 has entered fitting, feature scaling or selection.
 test,xx=read(keys[-1]);assert np.allclose(xyz,xx)
 T=min(ntrain,len(test));truth=test[:T]
 actual_t,actual_f,actual_z=force_data(keys[-1])
 tq=load(P('dyn')/keys[-1]/'qc.json')
 assert (T-1)*.5>tq['lastcontact_ms']
 Y=np.stack([z[:T]for z in y[:5]])
 t=clock();pred=(w@Y.reshape(5,-1)).reshape(truth.shape);detail['inference_ms']=(clock()-t)*1000
 t=clock();rollout=ar_apply(model,xt,T);ar['inference_ms']=(clock()-t)*1000
 t=clock();step=ar_apply(model,xt,T,truth);ar['step_inference_ms']=(clock()-t)*1000
 assert np.isfinite(rollout).all() and np.isfinite(step).all()
 ar.update(rollout=scores(truth,rollout),step_relL2=rel(truth[1:],step[1:]),step_avg=float(np.mean([rel(a,b)for a,b in zip(truth[1:],step[1:])])))
 detail.update(scores(truth,pred));detail['last']=rel(truth[-1],pred[-1])
 L=np.searchsorted(timegrid,actual_t[-1],side='right')
 fine=fc[:L];ft=timegrid[:L];ref=np.interp(ft,actual_t,actual_f)
 im=fine.argmax()
 curve.update(relL2=rel(ref,fine),peak_kN=float(fine[im]),ms=float(ft[im]),min_kN=float(fine.min()),window=float(ft[-1]))
 measured=phases(actual_z);estimated=phases(qest)
 val=dict(tag=tag,test=keys[6],T=T,end=(T-1)*.5,n=n,mean_baseline=rel(truth,Y.mean(0)),direct=detail,ar=ar,actual=measured,predicted=estimated,err={k:estimated[k]-measured[k]for k in measured},phase_fit_s=phase_s,phase_l=hparams,curve=curve)
 np.savez_compressed(dest/(tag+'.npz'),**model,train=xs,xyz=xyz,test_x=xt,w=w,pred=pred,truth=truth,one_step=step,rollout=rollout,train_peaks=ymax[:5],wstage=wstage,phase_pred=qest,wf=wf,fine=ft,ref=ref,pred_force=fine)
 print(tag,'L2',*[round(v,5)for v in [detail['relL2'],ar['step_relL2'],ar['rollout']['relL2']]],'peak',measured['peak_kN'],estimated['peak_kN'],flush=True)
 return val
if __name__=='__main__':
 assert [r['split']for r in csv.DictReader(open('dyn/manifest.csv'))]==['train']*20+['validation']*4+['test']*4
 from eligibility import validate_roles
 validate_roles([load(p)for p in P('dyn').glob('D*/qc.json')])
 assert len(list(P('dyn').glob('D*/qc.json')))==28
 dest.mkdir(exist_ok=False)
 for t in ['D01A','D01B','D02A','D02B']:
  results[t]=fit_case(t);write(dest/'metrics.json',results)
