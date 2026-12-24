from recover import *
def diagnostic():
 k='D01B5'
 dirs=which(k)
 h=np.vstack([np.load(P(f)/k/'hist.npy')for f in dirs]);r=calc(k,dirs,'new20')
 t,u,v,az=h.T[:4];force=az*r['m_kg'];e0=h[0,8];ke=h[:,8];ie=h[:,7]
 cuts=np.flatnonzero((v[:-1]<=0)&(v[1:]>0))+1
 print('reversals',t[cuts],u[cuts])
 data=[]
 for start,end in zip(cuts[:-1],cuts[1:]):
  idx=slice(start,end+1)
  data.append(dict(t0=t[start],t1=t[end],dmin_mm=-u[idx].max(),dmax_mm=-u[idx].min(),ke_max_J=ke[idx].max(),ke_pct=100*ke[idx].max()/e0,Fmin_kN=force[idx].min(),Fmax_kN=force[idx].max(),energy_change_J=ie[end]-ie[start],IE_span_J=np.ptp(ie[idx])))
 print(data)
 save('D01B5_cycles',data)
 print('peak, t, last, drift',r['peak_kN'],r['ms'],r['lastcontact_ms'],r['energy_drift_pct'])
 return r,data
if __name__=='__main__':diagnostic()
