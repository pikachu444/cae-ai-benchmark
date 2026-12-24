from post import *
from peaks import save,get
def qcheck(d):
 m=get(d/'mesh.json');r=get(d/'summary.json')
 z=np.load(d/'mesh.npz');xyz=z['xyz']
 eq=np.array([[1.,0.,0.],[.5,np.sqrt(.75),0.],[.5,1./np.sqrt(12),np.sqrt(2./3)]])
 qall=[];vol=[];nv=[];worst={}
 for k in ['PANEL','PAD','FRAME','BUSH']:
  tet=xyz[z[k][:,:4]-1];J=np.linalg.inv(eq)@(tet[:,1:]-tet[:,:1]);det=np.linalg.det(J)
  assert (det>0.).all()
  q=3/(np.linalg.norm(J,axis=(1,2))*np.linalg.norm(np.linalg.inv(J),axis=(1,2)))
  worst[k+'_qmin']=float(q.min())
  worst[k+'_low_xyz']=tet[q.argmin()].mean(0).tolist()
  qall.extend(q);vol.extend(det)
  iq=r[k+'_el_ip'][0]-1
  worst[k+'_peak_q']=float(qall[iq])
  n=tet[iq-(len(qall)-len(q))];worst[k+'_peak_maxedge']=float(np.linalg.norm(n[None]-n[:,None],axis=2).max())
 q=np.array(qall);v=np.array(vol);bad=q<.01
 worst.update(q_min=float(min(q)),num_poor=int(bad.sum()),poor_volume=float(v[bad].sum()/v.sum()),tag=d.name)
 (d/'quality.json').write_text(json.dumps(worst,indent=1))
 return worst
