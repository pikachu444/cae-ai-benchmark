from context import *
import numpy as np,zarr,traceback,shutil,re
from hidennbench.products.housing import Housing
from hidennbench.mesh import Mesh
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.references import calculix as cc
original=V/'out/E9_sensitivity'
base=V/'out/E9_equal_initial_force'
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
 g=zarr.open_group(str(COMP/'work/stores/E9_housing_press'/('E9_test_%04d.zarr'%i)),mode='r')
 z=np.load(ref);mu=z['mu'][i];q0=g['mesh/coords'][:].astype(float)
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
def job(i,h,nl):
 lab='E9_%04d_h%d_%s'%(i,round(100*h),'nl'if nl else'lin')
 d=base/lab
 if (d/'metrics.json').exists():return
 print(now(),'prepare',lab,flush=True)
 mu,q,fix,dl,forces,ids,w=prepare(i,h)
 controlled=rd(original/('E9_%04d_h160_nl'%i)/'metrics.json')['applied_z_N']
 scale=[b/a for a,b in zip(forces,controlled)]
 assert max(abs(c-1)for c in scale)<.15
 dl=[(e,k,p*fac)for (e,k,p),fac in zip(dl,scale)]
 raw=forces;forces=controlled
 z=np.load(ref);truth=z['U'][i,int(z['iz'])]
 data=dict(i=i,h=h,nl=nl,nodes=len(q.nodes),elements=len(q.conn_q),applied_z_N=forces,raw_N=raw,pressure_scale=scale,params=mu.tolist(),original_mm=truth,reference_sha=sha(ref),solver_sha=sha(P(shutil.which('ccx'))),code_sha=sha(P(cc.__file__)),probe=ids.tolist(),weights=w.tolist(),pressure='DLOAD',max_increment=.25)
 record(d,data);f=d/'job.inp'
 cc.write_inp(f,q.nodes,q.conn_q,'C3D10',mu[3],.38,fix,dloads=dl,nlgeom=nl,increments=8)
 s=f.read_text()
 if nl:
  s=s.replace('*STATIC, DIRECT\n1.250000000000e-01, 1.0','*STATIC\n0.125,1.0,0.0001,0.25')
  assert 'DIRECT' not in s
 s=s.replace('*NODE PRINT, NSET=NALL','*NODE PRINT, NSET=NALL, FREQUENCY=9999').replace('*END STEP','*NODE PRINT, NSET=FIX2,TOTALS=ONLY\nRF\n*END STEP')
 f.write_text(s);dump(d/'deck.json',dict(sha=sha(f)))
 print(now(),'solve',lab,len(q.nodes),forces,flush=True)
 assert len(q.nodes)<185000
 start=time.monotonic()
 with (d/'solver.log').open('xb')as fd:
  subprocess.run(['/usr/bin/time','-f','%e %M','-o','cost.txt','ccx','-i','job'],cwd=d,stdout=fd,stderr=subprocess.STDOUT,check=True)
 log=(d/'solver.log').read_text();assert 'Job finished' in log and '*ERROR'not in log
 u=cc.read_dat_displacements(d/'job.dat',len(q.nodes));val=float(w@u[ids,2])
 dat=(d/'job.dat').read_text();loads=re.findall(r'total force.*?time\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)',dat,re.I)
 assert loads and abs(float(loads[-1][0])-1)<1.e-6
 rf=list(map(float,loads[-1][1:]))
 assert np.isfinite(u).all() and abs(val)>1e-6
 if h==1.6 and not nl: assert abs(val/truth-1)<1e-4
 if not nl:assert abs(1+rf[2]/sum(forces))<.0001
 np.savez_compressed(d/'solution.npz',u=u,nodes=q.nodes,elems=q.conn_q)
 m=dict(**data,seconds=time.monotonic()-start,rf_N=rf,uz_mm=val,ratio_to_old=val/truth,peak_mm=float(abs(u[:,2]).max()))
 dump(d/'metrics.json',m);print(now(),'ok',lab,val,val/truth,rf,flush=True)
if __name__=='__main__':
 assert sha(ref)==rd(REP/'E9.json')['ccx_sha256']
 for h in [1.3,1.1]:
  for i in [16,24,32]:
   for nl in [False,True]:
    lab='E9_%04d_h%d_%s'%(i,round(h*100),'nl'if nl else'lin')
    if not(original/lab/'metrics.json').exists():continue
    job(i,h,nl)
    old=original/('E9_%04d_h160_nl'%i)
    orig=rd(old/'metrics.json')['uz_mm']if nl else rd(old/'metrics.json')['original_mm']
    a=rd(base/lab/'metrics.json')
    # A distinct pressure comparison may only reuse the geometry if connectivity and positions match.
    z=np.load(base/lab/'solution.npz');p=np.load(original/lab/'solution.npz')
    assert np.array_equal(z['elems'],p['elems']) and np.allclose(z['nodes'],p['nodes'],rtol=0,atol=1.e-7)
    dump(base/lab/'comparison.json',dict(name=lab,i=i,h=h,mode='NLGEOM'if nl else 'linear',ref160_mm=orig,uz_mm=a['uz_mm'],difference_pct=100*(a['uz_mm']/orig-1),scale=a['pressure_scale']))
    r=[rd(f)for f in sorted(base.glob('*/comparison.json'))]
    table(base/'summary.csv',r)
    (V/'out/status08.md').write_text(f"- E9 각 압력 영역의 초기 합력을 같게 맞춘 메시 비교 {len(r)}/12건. 자세한 결과는 E9_equal_initial_force/summary.csv에 보관.")
