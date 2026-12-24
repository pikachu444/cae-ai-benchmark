from start import *
from peaks import *
import shutil,traceback
rows=list(csv.DictReader(open('dyn/manifest.csv')))
def which(k):
 return [f for f in ['nominal','long','tail','release']+['part'+str(i)for i in range(1,40)] if (P(f)/k/'hist.npy').exists()]
def done(k):
 return (P('dyn')/k/'qc.json').is_file()
def ready(k):
 return k[-1]in '06' or 'RELEASE '+k+' ' in (here/'logs/impact').read_text()
def recover(k):
 d=here/'dyn'/k;d.mkdir(exist_ok=True)
 orig=here.parent/'pilot_010209'/'dyn'/k
 for suffix in ['.k','.json']:
  p=orig/(k+suffix)
  if not (d/p.name).exists():shutil.copyfile(p,d/p.name)
  assert sha(p)==sha(d/p.name)
 dirs=which(k);assert len(dirs)>0
 m=[get(P(f)/k/'summary.json')for f in dirs];hashes=[s['h3d']for s in m]
 sample=d/'samples.npz'
 if not sample.exists():
  task=cmd+'\n'+(here/'src/h3reader.py').read_text()+f"\nk={k!r};folders={dirs!r};hashes={hashes!r}\n"+(here/'src/native.py').read_text()
  response=pc(task,wait=240).splitlines()[-1].split(' ')
  data=base64.b64decode(response[-1]);assert hashlib.sha256(data).hexdigest()==response[-2]
  sample.write_bytes(data)
 z=np.load(sample)
 assert list(z['hashes'])==hashes
 u=z['u'];t=z['time'];a=z['native'];audit=json.loads(str(z['audit']))
 hm=np.vstack([np.load(P(f)/k/'hist.npy')for f in dirs])
 assert np.allclose(t,np.arange(len(t))*.5) and a[-1,0]>=t[-1] and hm[-1,0]-t[-1]<.56
 prev=np.load(orig/'samples.npz')
 assert abs(prev['xyz']-z['xyz']).max()<.003
 early=float(np.linalg.norm(u[:13]-prev['u'])/np.linalg.norm(prev['u']))
 i=a[:,3].argmax();j=a[:,1].argmax()
 r=calc(k,dirs,'initial8' if k[-1]in '06' else 'new20')
 r.update(tmax_mm=float(a[i,3]),node=int(a[i,4]),sampled_mm=float(a[j,1]),sampled_ms=float(a[j,0]),max_force_one_node=float(a[:,5].max()),max_under=float(a[:,7].max()),max_dec=float(a[:,8].max()),nframes=len(a),nfield=len(t),field_end=t[-1],prev_6ms=early,err=max(y['err']for y in audit),warnings=sorted({i for el in audit for i in el['warning']}),field_sha=sha(sample))
 passed=dict(release=r['free_ms']>=(.4 if k[-1]in '06' else 1) and r['end_v_mps']>0,
   addition=r['added_kg']<1e-6,energy=r['err']<5 and r['energy_drift_pct']<3,force=abs(r['contact_diff_pct'])<1 and abs(r['mom_diff_pct'])<1 and abs(r['impulse_err_pct'])<.1,early=early<.03,valid=np.isfinite(u).all() and r['max_under']<.1 and r['max_dec']<.1,starter=r['warnings']==['1084'])
 r['failed']=[v for v in passed if not passed[v]]
 print(time.ctime(),k,r['nfield'],*[round(r[q],5)for q in ['peak_kN','ms','lastcontact_ms','tmax_mm','prev_6ms','max_under','max_dec','err','energy_drift_pct']],r['failed'],flush=True)
 (d/'qc.json').write_text(json.dumps(r,allow_nan=False,indent=1))
if __name__=='__main__':
 keys=sys.argv[1:] or [r['label']for r in rows]
 for k in keys:
  if done(k) or not ready(k):continue
  try:recover(k)
  except Exception:print('HOLD',k,flush=True);traceback.print_exc()
 save('events',[get(P('dyn')/r['label']/'qc.json')for r in rows if done(r['label'])])

