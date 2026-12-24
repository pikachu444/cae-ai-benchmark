from metrics import *
from io import StringIO
import platform
def sha(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def dyn(tag):
 m,z=case(tag)
 d=P('dyn')/tag;deck=d/(tag+'.k')
 res=load(d/('resolved.json' if tag=='D02A0'else'result.json'))
 assert res['qc']['passed'] and res['sha']==sha(deck)==load(d/'request.json')['sha'] and res['map']['verified_welds']==len(m['connectors'])
 a=deck.read_text()
 get=lambda s:np.loadtxt(StringIO(a.split('*'+s+'\n')[1].split('*')[0]))
 n=get('NODE')[:,1:4];q=get('ELEMENT_SHELL').astype(int)
 x=n[q[:,2:]-1]
 areas=sum(np.linalg.norm(np.cross(x[:,i]-x[:,0],x[:,j]-x[:,0]),axis=1)/2 for i,j in [(1,2),(2,3)])
 mass=areas*np.asarray(m['thickness'])*7.85e-6
 assert areas.min()>0
 h=z['h'];tt=z['time'];dz=z['dz'];assert np.max(abs(tt-np.arange(13)*.5))<.005 and len(h)>=121 and len(dz)==len(h)
 assert np.max(abs(np.diff(h[:,1])*m['params']['mass']/np.diff(h[:,0])-h[1:,2]))<1.e-6
 assert np.max(abs(z['u'][0]))<.001 and np.max(abs(z['time']-h[:121:10,0]))<.005
 assert np.isfinite(z['u']).all()
 return dict(nodes=m['nodes'],shells=m['elements'],joints=len(m['connectors']),mass_kg=mass[q[:,1]!=2].sum().item(),FE_s=res['timing']['total_s'],energy_error=res['qc']['energy_error_full'],dw_err_mm=float(z['travel_diff_mm']),t_stop=res['qc']['t_stop'],v_end=res['history']['final_vz_m_s'],shaft_peak=float(h[:,2].max()),peak_time_ms=float(h[h[:,2].argmax(),0]),sha256=sha(deck),data_sha256=sha(d/'samples.npz'))
rows=list(csv.DictReader(open('dyn/manifest.csv')))
D={r['label']:dyn(r['label'])for r in rows}
assert len(D)==28 and len({d['sha256']for d in D.values()})==28
ph={}
for p in sorted(P('phone').glob('P*/ok.json')):
 r=load(p);d=p.parent
 assert r['checksum']==sha(d/'fe.inp') and np.isfinite(np.load(d/'sensor.npy')).all()
 assert max(abs(np.array(r['reaction_N'])-[0,0,4]))<.005
 ph[d.name]=r
assert len(ph)==56 and len({r['checksum']for r in ph.values()})==56
write('results/fem.json',dict(dynamic=D,static09=ph,oracle=platform.platform(),yaris=sha('../raw/yaris.zip'),designs=sha('../systems_v2/work/09_designs.csv'),source={str(f):sha(f)for f in list(P('mesher').glob('*.py'))+list(P('src').glob('*.py'))+list(P('ref').glob('*.py'))}))
for label,q in [('01',D),('02',D),('09',ph)]:
 a=[v for k,v in q.items()if k[1:3]==label or label=='09' and len(k)==4]
 if label=='09':print(label,len(a),np.mean([v['solve_s']for v in a]),max(v['rss_MiB']for v in a),min(v['minSICN']for v in a),max(abs(v['reaction_N'][2]-4)for v in a))
 else:print(label,len(a),np.mean([v['FE_s']for v in a]),max(abs(v['energy_error'])for v in a),max(v['dw_err_mm']for v in a),max(v['v_end']for v in a))
