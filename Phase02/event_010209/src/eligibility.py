from peaks import *
def validate_roles(records):
 manifest=list(csv.DictReader(open('dyn/manifest.csv')))
 roles={r['label']:r['split']for r in manifest}
 rec={r['k']:r for r in records}
 assert len(rec)==len(records)==len(roles)==28 and set(rec)==set(roles)
 grants=[]
 for k in roles:
  r=rec[k]
  if r['failed']:
   # A physically retained validation case. A reference for compression, never for release.
   assert r['failed']==['release'] and k=='D01B5' and roles[k]=='validation'
   info=list(csv.DictReader(open('report/D01B5_cycles.csv')))
   assert len(info)>=3 and r['max_dec']<.10 and r['travel_ms']<39.5 and r['ms']<39.5
   for c in info[-2:]:
    assert float(c['ke_pct'])<.3 and abs(float(c['energy_change_J']))<2
    assert max(-float(c['Fmin_kN']),float(c['Fmax_kN']))<.05*r['peak_kN']
   z=np.loadtxt('report/edge_nodes_D01B5_7-10.csv',delimiter=',')
   assert z[:,0].max()>243.8 and np.sum((z[:,4]>0)&(z[:,14]<-.5))>10
   assert (r['field_end']>243 and r['lastcontact_ms']>243)
   cap=min(rec['D01B'+j]['field_end']for j in '01234')
   assert cap==39.5
   h=np.vstack([np.load(P(m)/k/'hist.npy') for m in r['parts'].split('/')])
   assert h[h[:,0]>6.05][h[h[:,0]>6.05,3].argmax(),0]<cap
   # The field peak must also occur before the validation end for scalar model selection.
   a=np.load(P('dyn')/k/'samples.npz')['native']
   m0=a[a[:,0]<=cap,3].max()
   print('retained case peak (mm), validation and full',m0,r['tmax_mm'],flush=True)
   assert abs(m0-r['tmax_mm'])<.01
   grants.append(dict(k=k,split=roles[k],status='captured, release not established',validation_cap_ms=cap))
  else:
   assert r['lastcontact_ms']<r['field_end']+.1
   grants.append(dict(k=k,split=roles[k],status='rebound and separation'))
 return grants
if __name__=='__main__':
 a=[get(f) for f in sorted(P('dyn').glob('D*/qc.json'))]
 save('eligibility',validate_roles(a))
