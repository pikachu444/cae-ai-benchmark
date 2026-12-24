import sys,os,time,subprocess,json,csv,hashlib,itertools,resource,re
from pathlib import Path as P
import numpy as np,gmsh as g
from scipy.interpolate import LinearNDInterpolator
base=P(__file__).resolve().parents[1];os.chdir(base)
rows=list(csv.DictReader(open('../systems_v2/work/09_designs.csv',encoding='utf-8-sig')))
data={'P%02d'%int(r['pair'])+r['layout']:r for r in rows}
def make(k,h=4.,suffix=''):
 t0=time.monotonic();r=data[k];t=float(r['thickness_mm']);a=float(r['pad_spacing_mm'])/2
 step=P('phone/step')/(k+'.step') if int(r['pair']) else P('../systems_v2/step')/('09'+k[-1]+'.step')
 d=base/'phone'/(k+suffix)
 if d.exists(): raise RuntimeError('existing '+str(d))
 d.mkdir()
 g.initialize();g.option.setNumber('General.Terminal',0);g.option.setNumber('General.NumThreads',1)
 o=g.model.occ
 add=o.importShapes(str(step))
 assert len(add)==9
 # local flat rear panel of the PINE64, thickness 0.80; hard-mounted rim.
 plate=(3,o.addBox(-32.3,-84.2,-4.55,64.6,148.5,.8))
 arr,mp=o.fragment([plate],add);o.synchronize()
 assert len(arr)==10 and all(len(x)==1 for x in mp)
 mat={'PANEL':(2200,.35),'PAD':(20,.35),'FRAME':(69000,.33),'BUSH':(100000,.31)}
 groups={name:[] for name in mat}
 for dim,i in arr:
  vol=o.getMass(3,i)
  name='PANEL' if i==mp[0][0][1] else 'FRAME' if vol>500 else 'PAD' if vol>55 else 'BUSH'
  groups[name].append(i)
 assert list(map(len,groups.values()))==[1,4,1,4],groups
 for name,v in [('Mesh.MeshSizeMin',h*.34),('Mesh.MeshSizeMax',h),('Mesh.MeshSizeExtendFromBoundary',0),('Mesh.SecondOrderLinear',1),('Mesh.MinimumCirclePoints',10),('Mesh.Optimize',1)]:g.option.setNumber(name,v)
 g.model.mesh.generate(3);g.model.mesh.setOrder(2);g.model.mesh.renumberNodes()
 nid,vec,_=g.model.mesh.getNodes(); xyz=vec.reshape(-1,3)[np.argsort(nid)]
 assert len(nid)==nid.max()
 lines=['*HEADING','PinePhone mount, mm N MPa (engineering pilot)','*NODE']+['%d, %.9g, %.9g, %.9g'%(i+1,*coord) for i,coord in enumerate(xyz)]
 el=0;ids={};qmin=1
 for name,gg in groups.items():
  elems=[]
  for i in gg:
   typ,e,n=g.model.mesh.getElements(3,i)
   assert list(typ)==[11]
   # Gmsh 11 order 01,12,20,03,23,13. CCX C3D10 swaps the last two.
   ar=n[0].reshape(-1,10)[:,[0,1,2,3,4,5,6,7,9,8]].astype(int)
   qmin=min(qmin,float(g.model.mesh.getElementQualities(e[0],'minSICN').min()))
   elems.append(ar)
  elems=np.concatenate(elems);ids[name]=np.unique(elems)
  lines.append('*ELEMENT,TYPE=C3D10,ELSET='+name)
  for row in elems:
   el+=1;lines.append(str(el)+','+','.join(map(str,row)))
  lines+=['*MATERIAL,NAME='+name,'*ELASTIC','%g,%g'%mat[name],'*SOLID SECTION,ELSET='+name+',MATERIAL='+name]
 assert qmin>0
 for f,l in [('PANEL','PAD'),('PAD','FRAME'),('FRAME','BUSH')]:assert len(np.intersect1d(ids[f],ids[l]))>=12
 g.finalize()
 X,Y,Z=xyz.T
 clamp=ids['PANEL'];clamp=clamp[(np.isclose(abs(X),32.3)|np.isclose(abs(Y+9.95),74.25))[clamp-1]]
 lines+=['*NSET,NSET=EDGE']+[','.join(map(str,clamp[i:i+15])) for i in range(0,len(clamp),15)]
 lines+=['*NSET,NSET=ALLN,GENERATE',f'1,{len(X)},1','*BOUNDARY','EDGE,1,3','*STEP','*STATIC','*CLOAD']
 forces={}
 for sx,sy in itertools.product((-1,1),repeat=2):
  hc=ids['BUSH'];sel=(np.isclose(Z,-4.95-t-.8)&(abs(X-sx*8.5)<3.3)&(abs(Y+10-sy*7.5)<3.3))[hc-1];nodes=hc[sel];assert len(nodes)>4
  for n in nodes:
   forces[int(n)]=-1./len(nodes);lines.append('%d,3,%.12g'%(n,forces[int(n)]))
 lines+=['*NODE PRINT,NSET=ALLN','U','*NODE PRINT,NSET=EDGE,TOTALS=ONLY','RF','*END STEP']
 inp=d/'fe.inp';inp.write_text('\n'.join(lines)+'\n');mesh_s=time.monotonic()-t0
 np.savez_compressed(d/'mesh.npz',xyz=xyz,**ids)
 with (d/'run.log').open('w') as f:
  proc=subprocess.run(['/usr/bin/time','-f','%e %M','-o','cost.txt','ccx','fe'],cwd=d,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CCX_NPROC_EQUATION_SOLVER':'1'})
 assert proc.returncode==0 and 'Job finished' in (d/'run.log').read_text() and '*ERROR' not in (d/'run.log').read_text()
 raw=(d/'fe.dat').read_text();u=np.array([l.split() for l in raw.splitlines() if len(l.split())==4 and l.split()[0].isdigit()],float)
 assert len(u)==len(X)
 u=u[np.argsort(u[:,0]),1:];assert np.isfinite(u).all()
 R=np.array(list(map(float,raw.strip().splitlines()[-1].split())));assert abs(R[-1]-4)<.005 and np.linalg.norm(R[:2])<.005,R
 assert abs(u[clamp-1]).max()<1.e-6
 np.savez_compressed(d/'field.npz',u=u)
 ix=ids['PANEL']-1;ix=ix[np.isclose(Z[ix],-3.75)]
 gx,gy=np.meshgrid(np.linspace(-31,31,17),np.linspace(-82,62,37));grid=LinearNDInterpolator(xyz[ix,:2],u[ix])(gx,gy)
 assert np.isfinite(grid).all()
 np.save(d/'sensor.npy',grid)
 pads=ids['PAD']-1
 gaps=[]
 for sx,sy in itertools.product((-1,1),repeat=2):
  q=pads[(X[pads]*sx>0)&((Y[pads]+10)*sy>0)]
  av=lambda z:float(u[q[np.isclose(Z[q],z)],2].mean())
  gaps.append(av(-4.55)-av(-4.95))
 dt,kb=(d/'cost.txt').read_text().split()
 result=dict(id=k,checksum=hashlib.sha256(inp.read_bytes()).hexdigest(),nodes=len(X),elements=el,minSICN=qmin,h=h,mesh_s=mesh_s,solve_s=float(dt),rss_MiB=float(kb)/1024,force_N=-4,reaction_N=R.tolist(),peak_panel_mm=float(abs(u[ix,2]).max()),sensor_peak_mm=float(abs(grid[:,:,2]).max()),pad_mean_separation_mm=gaps,layout=r['layout'],pair=int(r['pair']),split=r['proposed_role'])
 (d/'ok.json').write_text(json.dumps(result));print('PASS',k,len(X),el,float(dt),result['peak_panel_mm'],flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:
  make(*([k[:4],float(k[5:]),k[4:]] if len(k)>4 else [k]))

