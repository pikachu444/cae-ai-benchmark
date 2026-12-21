"""Wait for complete NLGEOM evidence. Build fresh stores and POD using the original free DOFs."""
from context import *
import shutil,traceback
r=V/'out/E9_nlgeom_h160'
dest=V/'out/E9_new_reference';folder=dest/'stores/E9_housing_press'
msg=V/'out/status17.md'
def update(s):
 msg.write_text('- E9 NLGEOM 후속 작업은 '+s);print(now(),s,flush=True)
def materialize():
 import numpy as np,zarr
 from crashbench.data import CrashDataset
 from case_summary import ci
 from scipy.interpolate import RBFInterpolator
 original=COMP/'work/stores/E9_housing_press';meta=rd(REP/'E9.json')
 assert sha(original/'index.json')==meta['index_sha256']
 ids=meta['split'];parts={k:s for s in ids for k in ids[s]}
 assert len(parts)==240 and sha(r/'index.csv')==rd(r/'complete.json')['sha']
 assert {a['case']:a['split']for a in rows(r/'index.csv')}==parts
 tag=H/'results/e9_housing_test.npz';free=np.load(tag)['free'];iz=int(np.load(tag)['iz'])
 assert free[iz]==21064*3+2
 record(dest/'build',dict(index=sha(r/'index.csv'),source=sha(original/'index.json'),split=ids,dof=sha(tag)))
 idx=rd(original/'index.json');idx.update(version='E9_nlgeom_h160',reference_manifest=sha(r/'index.csv'))
 hashes={};design={}
 for i,(k,split) in enumerate(parts.items()):
  src=r/k;u=src/'u.npz';ref=rd(src/'verified.json');cfg=rd(src/'run.json')['config']
  assert cfg['nlgeom'] and cfg['h']==1.6 and sha(u)==ref['sha'] and sha(src/'job.inp')==ref['deck']
  q=folder/(k+'.zarr');old=original/q.name
  shutil.copytree(old,q)
  y=np.load(u)['u'];g=zarr.open_group(str(q),mode='r+')
  assert g['fields/displacement'].shape==(1,35149,3) and abs(y[21064,2]-ref['uz_mm'])<1.e-10
  g['fields/displacement'][0]=y.astype('f4')
  g.attrs.update(dict(solver='CalculiX C3D10 NLGEOM h=1.6 mm',response_sha256=ref['sha'],source_deck=ref['deck'],frozen_split=split))
  qread=zarr.open_group(str(q),mode='r')
  np.testing.assert_array_equal(qread['fields/displacement'][0],y.astype('f4'))
  par=qread['params'].attrs.asdict()
  design[k]=[(par[a['name']]-a['lo'])/(a['hi']-a['lo'])for a in idx['params']]
  hashes[k]=ref['sha']
  if (i+1)%30==0:update(f'비선형 변위 저장소 {i+1}/240건 재검산 중입니다.')
 dump(folder/'index.json',idx)
 for s in ids:
  ds=CrashDataset(folder/'index.json',s,['E9'])
  assert {v.run_id for v in ds.runs}==set(ids[s])
 dump(dest/'manifest.json',dict(hashes=hashes,split=ids,index=sha(folder/'index.json'),solver='NLGEOM'))
 update('입력 240건 확인 후 같은 180건으로 POD+RBF를 재학습 중입니다.')
 d=dest/'pod180'
 record(d,dict(source=sha(dest/'manifest.json'),train=ids['train'],test=ids['test'],basis_energy=1.-1.e-10,rbf='thin_plate_spline',degree=1,seed=7842))
 def block(s):
  X=np.array([design[k]for k in ids[s]])
  Y=np.stack([zarr.open_group(str(folder/(k+'.zarr')),mode='r')['fields/displacement'][0].ravel()[free]for k in ids[s]]).astype(float)
  return X,Y
 assert len(np.unique(list(design.values()),axis=0))==240
 X,Y=block('train');assert X.shape[0]==180
 start=time.monotonic();u,s,v=np.linalg.svd(Y,full_matrices=False)
 rank=min(len(s),np.searchsorted(np.cumsum(s*s)/sum(s*s),1.-1.e-10)+1)
 basis=v[:rank];coef=Y@basis.T;model=RBFInterpolator(X,coef,kernel='thin_plate_spline',degree=1)
 cost=time.monotonic()-start
 np.savez_compressed(d/'model.npz',X=X,basis=basis,coef=coef)
 x,target=block('test');assert len(x)==40
 start=time.monotonic();pred=model(x)@basis;infer=time.monotonic()-start
 f=np.load(d/'model.npz')
 np.testing.assert_allclose(pred,RBFInterpolator(f['X'],f['coef'],kernel='thin_plate_spline',degree=1)(x)@f['basis'],rtol=1.e-8,atol=1.e-11)
 rel=100*np.linalg.norm(pred-target,axis=1)/np.linalg.norm(target,axis=1);err=(pred[:,iz]-target[:,iz])*1000
 np.savez_compressed(d/'test.npz',ids=ids['test'],truth=target,pred=pred,free=free,iz=iz)
 table(d/'cases.csv',[dict(case=k,rel_pct=a,qoi_error_um=b)for k,a,b in zip(ids['test'],rel,err)])
 dump(d/'metrics.json',dict(rank=int(rank),train=180,test=40,fit_cpu_s=cost,infer_ms=infer*25,rel_pct=ci(rel),mae_um=ci(abs(err)),sha=sha(d/'test.npz')))
 update(f'POD+RBF 독립 40건 검산 완료. 상대 L2 평균 {rel.mean():.4f}%, 지정점 z 오차 {np.abs(err).mean():.3f} µm입니다. 신경망·TD·C-HiDeNN은 별도 검산 대상입니다.')
if __name__=='__main__':
 import psutil
 record(dest,dict(source=sha(r/'run.json'),split=sha(REP/'E9.json'),controller=sha(P(__file__))))
 try:
  update('비선형 기준해 전체 검산 대기 중입니다. 완료 후 저장소와 POD+RBF 180건을 자동 생성합니다.')
  while not(r/'complete.json').is_file():
   if subprocess.run(['tmux','has-session','-t','=cae-v2-nlref'],stderr=-3).returncode!=0 and not(r/'complete.json').exists():raise RuntimeError('inspect missing FE results')
   time.sleep(150)
  while psutil.virtual_memory().available<3400*1024**2 or shutil.disk_usage(dest).free<12*2**30:time.sleep(120)
  materialize()
 except Exception as e:
  traceback.print_exc();update('검토 대기입니다. '+type(e).__name__+' 기록은 logs/nlpost.log에 있습니다.');raise
