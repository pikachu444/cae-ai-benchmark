from metrics import *
dest=P('results/direct');dest.mkdir(exist_ok=False)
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
def response(h,travel,disp):
 assert np.min(np.diff(travel))>0 and travel[-1]>30
 i=np.argmax(h[:,1]);return dict(peak_kN=float(h[i,1]),peak_ms=float(h[i,0]),IE30_J=float(np.interp(30,travel,h[:,2])),travel_mm=float(travel[-1]),retreat_mm=float(-disp[-1,:,2].min()))
def fit_ar(y,x,xv,yv,xt):
 # POD basis from the training frames only. Preserve zero initial state.
 t=clock()
 F=y.reshape(5*13,-1);v,u=np.linalg.eigh(F@F.T);b=v>v.max()*1e-9;B=((u[:,b]/np.sqrt(v[b])).T@F)
 scale=v.max()**.5/10
 a=(F@B.T/scale).reshape(5,13,-1)
 def phi(x,prev,j):
  return np.r_[1.,x,j/12,(j/12)**2,x*j/12,prev]
 z=np.stack([phi(x[i],a[i,j],j)for i in range(5)for j in range(12)])
 delta=np.diff(a,axis=1).reshape(60,-1)
 def rollout(W,q,truth=None):
  last=np.zeros(a.shape[2]);out=[last]
  if truth is not None:ref=truth.reshape(13,-1)@B.T/scale
  for j in range(12):
   if truth is not None:last=ref[j]
   last=last+phi(q,last,j)@W;out.append(last)
  return (np.stack(out)@B*scale).reshape(y.shape[1:])
 val=1e99
 for reg in [.0001,.001,.01,.1,1.,10.]:
  W=np.linalg.solve(z.T@z+reg*np.eye(z.shape[1]),z.T@delta)
  loss=rel(yv,rollout(W,xv))
  if loss<val:val=loss;A=W;lam=reg
 train=clock()-t
 return dict(W=A,B=B,scale=scale),lambda truth=None:rollout(A,xt,truth),dict(val=val,reg=lam,train_s=train)
for k in ('01','02'):
 n=common_n(k)
 for a in 'AB':
  tag='D'+k+a
  tr=[case(tag+str(i))for i in range(5)]
  v=case(tag+'5')
  get=lambda z:z['u'][:,:n].astype(float)
  Y=np.stack([get(z) for m,z in tr]);yv=get(v[1])
  X=np.stack([flags(m['params']) for m,z in tr])
  xv=flags(v[0]['params']);tm=load(f'dyn/{tag}6/{tag}6.json')
  xt=flags(tm['params'])
  assert len(np.unique(np.vstack((X,xv,xt)),axis=0))==7
  xyz=tr[0][1]['xyz'][:n]
  assert all(np.allclose(z['xyz'][:n],xyz)for _,z in tr+[v])
  t=clock();flat=Y.reshape(5,-1);val=1e99
  for l in [-1,.75,1.5,3.,6.]:
   for r in [1e-5,.01,.2]:
    q=weight(X,xv[None],l,r);err=rel(yv,(q@flat).reshape(yv.shape))
    if err<val:val=err;params=(l,r)
  train=clock()-t
  H=np.stack([z['h'][:121,[2,3]] for m,z in tr]);D=np.stack([-z['dz'][:121] for m,z in tr])
  t=clock();w=weight(X,xt[None],*params)
  p=(w@flat).reshape(yv.shape);ph=np.column_stack((np.arange(121)*.05,(w@H.reshape(5,-1)).reshape(121,2)))
  pd=(w@D).ravel();infer1=(clock()-t)*1000
  model,predict,ar=fit_ar(Y,X,xv,yv,xt)
  t=clock();roll=predict();ar['inference13_ms']=(clock()-t)*1000
  test=case(tag+'6');assert np.allclose(test[1]['xyz'][:n],xyz)
  truth=get(test[1]);step=predict(truth)
  ar['step_relL2']=rel(truth[1:],step[1:]);ar['step_avg']=np.mean([rel(b,c)for b,c in zip(truth[1:],step[1:])]).item()
  ar['rollout']=scores(truth,roll)
  th=test[1]['h'][:121,[0,2,3]];td=-test[1]['dz'][:121]
  actual=response(th,td,truth);forecast=response(ph,pd,p)
  result=dict(fit=ar,actual=actual,predicted=forecast,err={s:forecast[s]-actual[s]for s in actual},direct=dict(**scores(truth,p),last=rel(truth[-1],p[-1]),val=val,train_s=train,inference13_ms=infer1,params=params),mean_baseline=rel(truth,Y.mean(0)),n=n)
  results[tag]=result
  print(tag,n,result['direct']['relL2'],ar['step_relL2'],ar['rollout']['relL2'],result['err'],flush=True)
  np.savez_compressed(dest/(tag+'.npz'),**model,xyz=xyz,pred=p,rollout=roll,one_step=step,truth=truth,train_x=X,test_x=xt,w=w,th=th,ph=ph,travel=td,pred_travel=pd)
  for i in range(7):
   m,z=case(tag+str(i));h=z['h'][:121,[0,2,3]]
   cases[tag+str(i)]=response(h,-z['dz'][:121],get(z))
write(dest/'metrics.json',results);write(dest/'responses.json',cases)
