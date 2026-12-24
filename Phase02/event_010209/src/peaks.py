from pathlib import Path as P
import numpy as np, json, os,re,csv,itertools,sys,hashlib
base=P(__file__).resolve().parents[1];os.chdir(base)
def get(p):return json.loads(P(p).read_bytes())
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def calc(k,dirs,tag):
 orig=base.parent/'pilot_010209'/'dyn'/k
 data=get(orig/(k+'.json'));m=data['params']['mass']
 cut=[];h=[];ds=[]
 for folder in dirs:
  d=base/folder/k;meta=get(d/'summary.json');a=np.load(d/'hist.npy')
  assert meta['original']==sha(orig/(k+'.k')) and m==meta['mass'] and len(a)==meta['cycles'] and np.all(np.isfinite(a)) and a.shape[1]==12
  assert meta['keys'][3].endswith(' AZ') and meta['keys'][4].endswith(' FNZ') and meta['keys'][5].endswith(' FTZ')
  cut.append(a)
  ds.append(meta)
  if (d/'h3.json').exists():h.append(get(d/'h3.json'))
 a=np.vstack(cut)
 t,u,v,az,fn,ft=a.T[:6];dt=a[:,11];hdt=(dt[:-1]+dt[1:])*.5
 assert abs(a[0,8]/(.5*m*data['params']['velocity']**2)-1)<.0001
 assert t[0]==0 and np.min(np.diff(t))>0 and np.all(abs(np.diff(t)-dt[:-1])<np.where(t[1:]>=100.,1.3e-4,2.e-5))
 # ASCII history exports round above 100 ms. Also verify the accumulated time.
 assert np.max(abs(t[1:]-np.cumsum(dt[:-1])))<1.e-4
 F=m*az
 i=F.argmax();j=u.argmin();q=np.where(abs(F)>1.e-6)[0];s=np.where(t<6.05)[0]
 Fc=-np.diff(fn+ft)[1:]/hdt[:-1];Fv=m*np.diff(v)[1:]/hdt[:-1]
 ic=Fc.argmax();iv=Fv.argmax()
 close=np.sum(F[1:-1]*hdt[:-1]);p=m*(v[-1]-v[0])
 old=np.load(orig/'samples.npz')['h'];j0=old[:,2].argmax()
 b=a[:,7:11].sum(1)
 row=dict(k=k,set=tag,parts='/'.join(dirs),n=len(a),end_ms=t[-1],m_kg=m,old_kN=old[j0,2],old_ms=old[j0,0],initial_kN=F[s].max(),peak_kN=F[i],ms=t[i],contact_kN=Fc[ic],contact_time=t[ic+2],mom_kN=Fv[iv],mom_time=t[iv+1],contact_diff_pct=100*(Fc[ic]/F[i]-1),mom_diff_pct=100*(Fv[iv]/F[i]-1),contact_rms_kN=np.sqrt(np.mean((F[2:]-Fc)**2)),mom_rms_kN=np.sqrt(np.mean((F[1:-1]-Fv)**2)),momentum_Ns=p,integral_Ns=close,impulse_err_pct=(close/p-1)*100,contact_Ns=-(fn[-1]+ft[-1]),lastcontact_ms=t[q[-1]],end_v_mps=v[-1],travel_mm=-u[j],travel_ms=t[j],free_ms=t[-1]-t[q[-1]],end_force=F[-1],added_kg=max(abs(a[:,6])),energy_drift_pct=100*max(abs(b/b[0]-1)),step_min_us=min(dt)*1000,step_max_us=max(dt)*1000,sha=meta['original'])
 if len(h)==len(dirs):
  p=max(h,key=lambda r:r['peak_tmax'])
  sampled=max(h,key=lambda r:r['peak_inst'])
  row.update(tmax_mm=p['peak_tmax'],tmax_node=p['peak_node'],inst_mm=sampled['peak_inst'],inst_ms=sampled['peak_inst_t'],disp_deficit_mm=max(z['max_deficit']for z in h),tmax_drop_mm=max(z['max_step_drop']for z in h),maxnodal_kN=max(z['contact']for z in h))
 return row
def save(name,rows):
 keys=dict.fromkeys(k for r in rows for k in r)
 with open('report/'+name+'.csv','w')as f:
  w=csv.DictWriter(f,fieldnames=list(keys));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 short=[];extended=[]
 for d in sorted(P('oc').glob('D*')):
  k=d.name;short.append(calc(k,['oc'],'short'))
  ds=[f for f in ['long','tail','release','nominal','rest','rest2']if (P(f)/k/'hist.npy').exists()]
  if ds:
   r=calc(k,ds,'extended');extended.append(r)
   print(k,' '.join(str(round(r[x],5)) for x in ['old_kN','initial_kN','peak_kN','ms','contact_kN','mom_kN','travel_mm','travel_ms','lastcontact_ms','end_v_mps','free_ms','energy_drift_pct','impulse_err_pct']),round(r.get('tmax_mm',-1),4))
 for name,rows in [('first_window',short),('impact',extended)]:
  save(name,rows)
  print(name,len(rows),{k:round(max(abs(r[k])for r in rows),9)for k in ['contact_diff_pct','mom_diff_pct','contact_rms_kN','mom_rms_kN','impulse_err_pct','energy_drift_pct','added_kg','step_max_us']})

