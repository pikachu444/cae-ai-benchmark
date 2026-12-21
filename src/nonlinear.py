from context import *
import numpy as np,zarr,traceback,shutil,re
from hidennbench.products.housing import Housing
from hidennbench.mesh import Mesh
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.references import calculix as cc
base=V/'out/E9_nlgeom_h160'
folder=COMP/'work/stores/E9_housing_press'
meta=rd(REP/'E9.json')
params=rd(folder/'index.json')['params']
ref=H/'results/e9_housing_test_ccx.npz'
def probe(nodes,e,x):
 # C3D10 quadratic interpolation on the original material point on the bottom face.
 t=nodes[e[:,:4]];ix=np.where(((x>=t.min(1)-1.e-5)&(x<=t.max(1)+1.e-5)).all(1))[0]
 u=np.linalg.solve((t[ix,1:]-t[ix,:1]).transpose(0,2,1),(x-t[ix,0])[...,None])[:,:,0]
 l=np.column_stack([1-u.sum(1),u]);j=l.min(1).argmax();assert l[j].min()>-1e-4
 a,b,c,d=l[j];w=np.r_[l[j]*(2*l[j]-1),4*a*b,4*b*c,4*c*a,4*a*d,4*b*d,4*c*d]
 assert np.max(abs(w@nodes[e[ix[j]]]-x))<1.e-5
 return e[ix[j]],w
def prepare(i,h):
 g=zarr.open_group(str(COMP/'work/stores/E9_housing_press'/(i+'.zarr')),mode='r')
 mu=np.array([g['params'].attrs[a['name']] for a in params]);q0=g['mesh/coords'][:].astype(float)
 m=Housing(h=h)
 if h==1.6:
  t=g['mesh/tets'][:];n=t[:,:4].max()+1
  mesh=Mesh(q0[:n],t[:,:4].copy())
  m.mesh=Mesh(mesh.nodes-[0.,0.,mesh.nodes[:,2].min()],mesh.elems.copy())
  q=QuadraticFEM(mesh)
  assert np.array_equal(q.conn_q,t) and np.allclose(q.nodes,q0,atol=5.e-6)
  m.fixed=np.setdiff1d(np.arange(3*len(q0)),np.load(H/'results/e9_housing_test.npz')['free'])
 else:
  m.build_mesh();m.setup()
  mesh=Mesh(m._morpher.nodes(mu[:3]),m.mesh.elems.copy());q=QuadraticFEM(mesh)
 assert mesh.signed_volumes().min()>0
 ids,w=probe(q.nodes,q.conn_q,q0[21064])
 fix={c:m.fixed[m.fixed%3==c]//3 for c in range(3)}
 dl=[];forces=[]
 for n,pressure in enumerate(mu[4:]):
  f=m.load_facets(n);a,b,c=mesh.nodes[f].transpose(1,0,2)
  area=np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2
  elem=m.mesh.element_of_facets(f);dl.append((elem,cc.tet_faces_of(m.mesh.elems,elem,f),pressure))
  forces.append(float(area*pressure))
 assert max(abs(q.nodes[ids,2]@w-q0[21064,2]),0)<1.e-4
 return mu,q,fix,dl,forces,ids,w
def solve(k,split):
 d=base/k
 reused={'E9_test_0016','E9_test_0024','E9_test_0032'}
 if (d/'verified.json').exists():
  assert sha(d/'u.npz')==rd(d/'verified.json')['sha']
  return
 mu,q,fix,dl,forces,ids,w=prepare(k,1.6)
 cfg=dict(solver=sha(P(shutil.which('ccx'))),cc=sha(P(cc.__file__)),case=k,split=split,params=mu.tolist(),h=1.6,nlgeom=True,pressure='DLOAD',nominal_N=forces,origin=meta['index_sha256'],probe=21064,max_increment=.25)
 if not (d/'run.json').exists():record(d,cfg)
 assert rd(d/'run.json')['config']==cfg
 f=d/'job.inp'
 if not f.exists():
  cc.write_inp(f,q.nodes,q.conn_q,'C3D10',mu[3],.38,fix,dloads=dl,nlgeom=True,increments=8)
  s=f.read_text().replace('*STATIC, DIRECT\n1.250000000000e-01, 1.0','*STATIC\n0.125,1.0,0.0001,0.25')
  assert 'DIRECT' not in s and 'NLGEOM' in s
  s=s.replace('*NODE PRINT, NSET=NALL','*NODE PRINT, NSET=NALL, FREQUENCY=9999').replace('*END STEP','*NODE PRINT, NSET=FIX2,TOTALS=ONLY\nRF\n*END STEP')
  f.write_text(s);dump(d/'deck.json',dict(sha=sha(f)))
 assert sha(f)==rd(d/'deck.json')['sha']
 work=d
 if k in reused:
  work=V/'out/E9_sensitivity'/('E9_'+k[-4:]+'_h160_nl')
  assert sha(work/'job.inp')==sha(f) and rd(work/'metrics.json')['solver_sha']==cfg['solver']
 elif not(d/'solver.log').exists():
  print(now(),'ccx',k,split,flush=True)
  with (d/'solver.log').open('xb')as log:
   subprocess.run(['/usr/bin/time','-f','%e %M','-o','cost.txt','ccx','-i','job'],cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
 log=(work/'solver.log').read_text();assert 'Job finished' in log and '*ERROR'not in log
 u=cc.read_dat_displacements(work/'job.dat',len(q.nodes))
 loads=re.findall(r'total force.*?time\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)',(work/'job.dat').read_text(),re.I)
 assert loads and abs(float(loads[-1][0])-1)<1.e-6 and np.isfinite(u).all() and u.shape==(35149,3)
 rf=list(map(float,loads[-1][1:]));assert rf[2]<0 and np.max(abs(u.ravel()[np.setdiff1d(np.arange(u.size),free)]))<1.e-6
 if k in reused:np.testing.assert_array_equal(np.load(work/'solution.npz')['u'],u)
 np.savez_compressed(d/'u.npz',u=u,mu=mu)
 vals=dict(case=k,split=split,reused=k in reused,ref_dir=str(work),deck=sha(f),sha=sha(d/'u.npz'),uz_mm=float(u[21064,2]),reaction_z_N=rf[2],seconds=float((work/'cost.txt').read_text().split()[0]))
 dump(d/'verified.json',vals);print(now(),'checked',k,vals['uz_mm'],flush=True)
def status():
 r=[rd(f)for f in sorted(base.glob('E*/verified.json'))];fail=len(list(base.glob('E*/failed.json')))
 if r:table(base/'index.csv',r)
 n=[sum(a['split']==s for a in r)for s in ('train','val','test')];re=sum(a['reused'] for a in r)
 (V/'out/status15.md').write_text(f"### E9 새 기준해 · h=1.6 mm NLGEOM\n- 검산 {len(r)}/240건. 학습 {n[0]}/180, 검증 {n[1]}/20, 시험 {n[2]}/40. 같은 덱 재사용 {re}건, 신규 {len(r)-re}건. 보류 {fail}건. 기존 선형 기준의 예측은 새 기준해 순위에서 제외.")
 return len(r)
if __name__=='__main__':
 import psutil
 split=meta['split'];ids={k:s for s,ks in split.items()for k in ks}
 free=np.load(H/'results/e9_housing_test.npz')['free']
 assert [len(split[x])for x in ('train','val','test')]==[180,20,40] and len(ids)==240 and sha(folder/'index.json')==meta['index_sha256']
 if not(base/'run.json').exists():record(base,dict(split=split,h=1.6,solver=sha(P(shutil.which('ccx'))),index=sha(folder/'index.json'),version=sha(P(__file__))))
 assert rd(base/'run.json')['config']['version']==sha(P(__file__))
 first=['E9_test_%04d'%i for i in (16,24,32)]
 for k in first+sum([split[x] for x in ('train','val','test')],[]):
  if (base/k/'verified.json').exists() or (base/k/'failed.json').exists():continue
  while psutil.virtual_memory().available<1400*1024**2 or shutil.disk_usage(base).free<12*2**30:time.sleep(90)
  try:solve(k,ids[k])
  except Exception as err:
   traceback.print_exc();dump(base/k/'failed.json',dict(error=traceback.format_exc(),at=now()))
   if k in first or len(list(base.glob('E*/failed.json')))>=3:status();raise
  status()
 if status()==240:dump(base/'complete.json',dict(sha=sha(base/'index.csv'),at=now()))
