from peaks import *
from metrics import rel
from pathlib import Path as P
def previous():
 a=[];splits=[]
 old=P('../pilot_010209/results')
 for tag in ('D01A','D01B','D02A','D02B'):
  k=tag+'6'
  qc=get(P('dyn')/k/'qc.json')
  z=np.load('results/direct/'+tag+'.npz')
  n=z['truth'].shape[1];t=np.arange(len(z['truth']))*.5
  methods=[]
  for model,kind in [('direct','pred'),('direct','rollout'),('direct','one_step'),('Transolver_2x32','pred'),('CrashtralLite_S','pred')]:
   fn=(tag if model=='direct'else k)+'.npz'
   name=kind if model=='direct'else model
   if model!='direct' and not P('results',model,'recovered.json').exists():continue
   prev=np.load(old/model/fn)
   current=np.load(P('results')/model/fn)
   y=z['truth']
   p=current[kind][:len(t),:n]
   assert np.array_equal(y,current['truth'][:len(t),:n])
   i=int(kind=='one_step')
   pp=prev[kind][i:13,:n];yy=prev['truth'][i:13,:n];assert len(pp)==13-i
   a.append(dict(k=k,model=name,old_pct=100*rel(yy,pp),old_on_updated_pct=100*rel(y[i:13],pp),updated_pct=100*rel(y[i:13],p[i:13]),updated_common_event_pct=100*rel(y[i:],p[i:])))
   for tag1,start,stop in [('early',.5,6.),('compression',6.5,qc['travel_ms']),('after_max',qc['travel_ms'],t[-1]),('common_span',.5,t[-1])]:
    ii=(t>=start)&(t<=stop)
    if not ii.any():continue
    r=y[ii];v=p[ii];err=v-r
    axial=((err[:,:,2])**2).sum()/max((err**2).sum(),1.e-10)
    mean_field=((err.mean(axis=1))**2).sum()*n/max((err**2).sum(),1.e-10)
    splits.append(dict(k=k,model=name,stage=tag1,start=t[ii][0],end=t[ii][-1],rel_pct=100*rel(r,v),rms_mm=np.sqrt(np.mean(np.sum(err**2,axis=2))),axial_error_energy_pct=100*axial,uniform_error_energy_pct=100*mean_field,max_from_t0_mm=np.max(np.linalg.norm(r,axis=-1)),pred_max_from_t0_mm=np.max(np.linalg.norm(v,axis=-1))))
 save('pilot_comparison',a);save('phase_errors',splits)
 for b in splits:
  if b['k']=='D01B6' and b['stage'] in ['compression','after_max']:
   print(b['model'],b['stage'],*[round(b[j],2)for j in ['rel_pct','rms_mm','axial_error_energy_pct','max_from_t0_mm','pred_max_from_t0_mm']])
def convergence():
 a=[]
 for design in ['P02A','P02B','P06A','P06B','P18A','P18B']:
  d=design+'_L4_H30'
  other=(design+'_L4_H25_F15_v3')if design.startswith('P18')else(design+'_L4_H45')
  field=np.load(P('phone',d,'sensor.npy'));ref=np.load(P('../reliability_010209/phone',other,'sensor.npy'))
  a.append(dict(case=design,fixed=d,other=other,change_L2_ref_h30_pct=100*rel(field,ref),grid_abs_Z_um=np.max(abs(field[:,:,2]))*1000,other_um=np.max(abs(ref[:,:,2]))*1000))
 save('mesh_test',a)
 print('fixed vs other, %',[(r['case'],round(r['change_L2_ref_h30_pct'],3))for r in a])
if __name__=='__main__':
 previous();convergence()
