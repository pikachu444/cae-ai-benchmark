from context import *
import numpy as np,zarr,scipy
from scipy.interpolate import RBFInterpolator
def run(e):
 tag={'E8':'e8_chip_warpage','E9':'e9_housing'}[e];folder=next((COMP/'work/stores').glob(e+'_*'))
 m=rd(REP/(e+'.json'));ids=m['split']
 assert list(map(len,[ids['train'],ids['val'],ids['test']]))==[180,20,40] and len(set(sum(ids.values(),[])))==240
 ref=H/'results'/(tag+'_test_ccx.npz')
 assert sha(ref)==m['ccx_sha256'] and m['index_sha256']==sha(folder/'index.json')
 tagfile=H/'results'/(tag+'_test.npz')
 t=np.load(tagfile);free=t['free'];iz=t['iz'].item()
 par=rd(folder/'index.json')['params']
 d=V/'out/pod180'/e
 record(d,dict(split=ids,ccx=sha(ref),aux=sha(tagfile),index=sha(folder/'index.json'),kernel='thin_plate_spline',degree=1,energy=1-1.e-10,scipy=scipy.__version__,numpy=np.__version__,zarr=zarr.__version__))
 hashes={}
 def sample(k):
  g=zarr.open_group(str(folder/(k+'.zarr')),mode='r');z=g['fields/displacement'][0].ravel()[free];c=dict(g['params'].attrs)
  x=[(c[a['name']]-a['lo'])/(a['hi']-a['lo'])for a in par]
  hashes[k]=hashlib.sha256(z.tobytes()+np.array(x).tobytes()).hexdigest()
  return x,z
 def block(s):
  x,y=zip(*(sample(k)for k in ids[s]));return np.array(x),np.array(y,float)
 X,Y=block('train');a=time.monotonic()
 U,s,b=np.linalg.svd(Y,full_matrices=False)
 r=min(len(s),np.searchsorted(np.cumsum(s*s)/np.sum(s*s),1-1.e-10)+1);basis=b[:r];coef=Y@basis.T
 model=RBFInterpolator(X,coef,kernel='thin_plate_spline',degree=1)
 fit_s=time.monotonic()-a
 np.savez_compressed(d/'model.npz',basis=basis,coef=coef,X=X)
 test,original=block('test');target=np.load(ref)['U']
 assert np.array_equal(target.astype(np.float32),original) and len(np.unique(np.vstack([X,test]),axis=0))==220
 ts=time.monotonic();pred=model(test)@basis;sec=time.monotonic()-ts
 w=np.load(d/'model.npz');check=RBFInterpolator(w['X'],w['coef'],kernel='thin_plate_spline',degree=1)(test)@w['basis']
 np.testing.assert_allclose(pred,check,rtol=1e-8,atol=1e-12)
 errors=np.linalg.norm(pred-target,axis=1)/np.linalg.norm(target,axis=1);dev=(pred[:,iz]-target[:,iz])*1000
 np.savez_compressed(d/'test.npz',ids=ids['test'],truth=target,pred=pred,free=free,iz=iz)
 table(d/'cases.csv',[dict(case=k,rel_l2=u,qoi_error_um=v)for k,u,v in zip(ids['test'],errors,dev)])
 result=dict(rank=int(r),train=180,val_used=0,test=40,fit_s=fit_s,batch_ms_per_case=sec*25,rel_l2_pct=float(errors.mean()*100),mae_um=float(abs(dev).mean()),replay=True,output_sha=sha(d/'test.npz'))
 dump(d/'data_sha.json',hashes);dump(d/'metrics.json',result);print(e,result,flush=True)
if __name__=='__main__':
 for e in sys.argv[1:]or ['E8','E9']:run(e)

