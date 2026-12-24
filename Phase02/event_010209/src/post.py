from pathlib import Path as P
import numpy as np, json, os,re,csv,itertools,sys,hashlib
base=P(__file__).resolve().parents[1]; os.chdir(base)
def surface(xyz,elem,u):
 lookup={tuple(sorted(p)):4+i for i,p in enumerate([(0,1),(1,2),(0,2),(0,3),(1,3),(2,3)])}
 faces=[]
 for i,j,k in itertools.combinations(range(4),3):
  ar=elem[:,[i,j,k,lookup[i,j],lookup[j,k],lookup[i,k]]]-1
  faces.append(ar[np.all(abs(xyz[ar,2]+3.75)<1e-6,axis=1)])
 face=np.vstack(faces)
 A=xyz[face[:,:3],:2];mi=A.min(1)-1e-6;ma=A.max(1)+1e-6
 gx,gy=np.meshgrid(np.linspace(-31,31,17),np.linspace(-82,62,37));grid=np.empty(gx.shape+(3,))
 for r,c in np.ndindex(gx.shape):
  q=np.array([abs(gx[r,c]),gy[r,c]])
  for f in np.where(np.all((mi<=q)&(ma>=q),1))[0]:
   a,b=np.linalg.solve((A[f,:2]-A[f,2]).T,(q-A[f,2]));z=1-a-b
   if min(a,b,z) < -1.e-6:continue
   wt=np.array([a*(2*a-1),b*(2*b-1),z*(2*z-1),4*a*b,4*b*z,4*a*z])
   assert abs(wt@xyz[face[f],:2]-q).max()<1.e-5
   grid[r,c]=wt@u[face[f]]
   if gx[r,c]<0:grid[r,c,0]*=-1
   break
  else:raise ValueError(q)
 return grid
def one(d):
 m=json.loads((d/'mesh.json').read_bytes());assert 'Job finished' in (d/'run.log').read_text()
 assert hashlib.sha256((d/'fe.inp').read_bytes()).hexdigest()==m['inp']
 mesh=np.load(d/'mesh.npz');xyz=mesh['xyz']
 s=(d/'fe.dat').read_text()
 def fetch(st,n):
  text=s.split(st,1)[1].split('\n\n',1)[1].split('\n\n')[0].strip()
  rows=np.fromstring(text,sep=' ').reshape(-1,n)
  assert np.isfinite(rows).all()
  return rows
 U=fetch('displacements (vx',4)
 assert len(U)==len(xyz) and (U[:,0]==1+np.arange(len(xyz))).all()
 u=U[:,1:]
 assert abs(u[mesh['edge']-1]).max()<1e-7 and abs(u[mesh['sym']-1,0]).max()<1e-7
 rf=fetch('total force (fx',3)[0];assert abs(rf[2]-2)<1e-4 and abs(rf[1])<1e-4
 grid=surface(xyz,mesh['PANEL'],u)
 np.save(d/'sensor.npy',grid)
 ids=np.unique(mesh['PANEL'])-1;ids=ids[np.isclose(xyz[ids,2],-3.75)]
 p=ids[abs(u[ids,2]).argmax()]
 res=dict(tag=d.name,n=m['nodes'],rfZ_N=rf[2]*2,force_hash=m['load_hash'],peak_um=1000*abs(u[p,2]),peak_xy=xyz[p,:2].tolist(),center_um=-1000*grid[18,8,2],grid_um=1000*abs(grid[:,:,2]).max(),minQ=min(m['minSICN'].values()))
 start=0
 for name in ['PANEL','PAD','FRAME','BUSH']:
  rows=fetch('for set '+name+' and time',8)
  el=mesh[name];assert len(rows)==len(el)*4
  assert np.all(rows[:,0]==1+start+np.arange(len(rows))//4) and np.all(rows[:,1]==1+np.arange(len(rows))%4)
  start+=len(el)
  x,y,z,xy,xz,yz=rows[:,2:].T
  vm=np.sqrt(.5*((x-y)**2+(y-z)**2+(z-x)**2)+3*(xy**2+xz**2+yz**2))
  geom=xyz[el[:,:4]-1];v=np.linalg.det(geom[:,1:]-geom[:,0:1])/6
  assert v.min()>0
  wt=np.repeat(v,4)/4
  ip=(geom*.447213595499957+geom.sum(1)[:,None,:]*.138196601125011).reshape(-1,3)
  ix=vm.argmax();res[name]=vm[ix];res[name+'_xyz']=ip[ix].tolist()
  res[name+'_el_ip']=rows[ix,:2].astype(int).tolist()
  res[name+'_volume']=v.sum()
  if name=='BUSH':continue
  spots=m['hot'] if name!='FRAME' else m['corners']+m['hot']
  stats=[]
  for x,y in spots:
   mask=(ip[:,0]-x)**2+(ip[:,1]-y)**2<=1.5**2
   if mask.sum()>2:
    stats.append([x,y,np.average(vm[mask],weights=wt[mask]),vm[mask].max(),wt[mask].sum()])
  res[name+'_regions']=stats
  res[name+'_avg']=max(r[2]for r in stats)
 (d/'summary.json').write_text(json.dumps(res,indent=1,allow_nan=False))
 return res
def report():
 rows=[]
 for d in sorted(P('phone').glob('P*')):
  if not (d/'run.log').exists() or 'Job finished' not in (d/'run.log').read_text():continue
  r=one(d) if not (d/'summary.json').exists() or '--all' in sys.argv else json.loads((d/'summary.json').read_bytes())
  print(d.name,r['force_hash'][:6],*[round(r[k],4)for k in ['peak_um','grid_um','center_um','PANEL','PANEL_avg','FRAME','FRAME_avg','PAD','BUSH']],*[np.round(r[k+'_xyz'],2).tolist()for k in ['PANEL','FRAME']],flush=True)
  rows.append(r)
 with open('report/static.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':report()
