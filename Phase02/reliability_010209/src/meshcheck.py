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
def compare(a,b):
 left,right=[P('phone')/tag for tag in (a,b)]
 if not (right/'summary.json').exists() or not (left/'summary.json').exists():return
 x,y=[get(d/'summary.json')for d in (left,right)]
 u,v=[np.load(d/'sensor.npy') for d in (left,right)]
 assert x['force_hash']==y['force_hash']
 assert get(left/'mesh.json')['step']==get(right/'mesh.json')['step']
 r=dict(coarse=a,fine=b,vector_l2_pct=100*np.linalg.norm(u-v)/np.linalg.norm(v),uz_l2_pct=100*np.linalg.norm((u-v)[:,:,2])/np.linalg.norm(v[:,:,2]),max_error_um=np.max(np.linalg.norm(u-v,axis=2))*1000)
 for k in ['grid_um','peak_um','center_um','FRAME','PANEL','PAD','BUSH','FRAME_avg','PANEL_avg','PAD_avg']:
  r[k+'_diff_pct']=100*(y[k]-x[k])/y[k]
 for name in ['FRAME','PANEL','PAD']:
  l,f=[np.array(z[name+'_regions'])for z in [x,y]]
  assert np.allclose(l[:,:2],f[:,:2])
  r[name+'_rel_l2_region']=100*np.linalg.norm(l[:,2]-f[:,2])/np.linalg.norm(f[:,2])
  r[name+'_pct_at_hot']=100*(1-l[f[:,2].argmax(),2]/f[:,2].max())
 r['disp_within_2pct']=r['vector_l2_pct']<2 and abs(r['grid_um_diff_pct'])<2 and abs(r['peak_um_diff_pct'])<2
 return r
def main():
 qs=[];compared=[];diff=[];overview=[]
 for d in sorted(P('phone').glob('P*')):
  if not (d/'summary.json').exists():continue
  q=qcheck(d)if not(d/'quality.json').exists() else get(d/'quality.json')
  qs.append(q)
  r=get(d/'summary.json')
  initial=P('../pilot_010209/phone')/d.name.split('_')[0]
  a=np.load(d/'sensor.npy');b=np.load(initial/'sensor.npy')
  overview.append(dict(tag=d.name,u=r['grid_um'],surf=r['peak_um'],vc=r['center_um'],P=r['PANEL'],F=r['FRAME'],Pbar=r['PANEL_avg'],Fbar=r['FRAME_avg'],qmin=q['q_min'],np=q['num_poor'],QP=q['PANEL_peak_q'],QF=q['FRAME_peak_q'],hF=q['FRAME_peak_maxedge'],hP=q['PANEL_peak_maxedge'],old=abs(b[:,:,2]).max()*1000,oldL2_pct=100*np.linalg.norm(a-b)/np.linalg.norm(a)))
 for g in ['P02','P06','P18']:
  for m in 'AB':
   lab=g+m+'_'
   tasks=[('L3_H45','L4_H45'),('L4_H45','L4_H30')] if g!='P18' else [('L2_H65','L3_H65'),('L3_H65','L4_H65'),('L3_H40','L4_H40'),('L3_H25','L4_H25'),('L4_H65','L4_H40'),('L4_H40','L4_H25'),('L4_H25','L4_H25_F15_v3')]
   for l,h in tasks:
    r=compare(lab+l,lab+h)
    if r:compared.append(r)
 save('quality',qs);save('overview',overview);save('refinement',compared)
 for q in overview:
  if 'F15' in q['tag'] or 'H25' in q['tag'] or 'H30' in q['tag']:
   print(q['tag'],*[round(v,5)for v in list(q.values())[1:]])
 print('envelope')
 for r in compared:
  if r['fine'].endswith(('H30','H25','v3')):print(r['coarse'],r['fine'],*[round(r[k],4) for k in ['vector_l2_pct','grid_um_diff_pct','FRAME_diff_pct','PANEL_diff_pct','FRAME_rel_l2_region','PANEL_rel_l2_region']])
if __name__=='__main__':main()
