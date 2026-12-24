from pc_bundle import *
from peaks import get
import traceback,csv,hashlib
keys=['Transolver_2x32','CrashtralLite_S']
labels=list(csv.DictReader(open('dyn/manifest.csv')))
def files():
 return [here/'dyn'/s['label']/'qc.json' for s in labels]
def ready():
 return all(p.is_file() for p in files())
def validate():
 a=[get(p) for p in files()]
 from eligibility import validate_roles
 validate_roles(a)
 assert len(a)==len(set(r['sha']for r in a))==28

 hashes={r['k']:r['field_sha'] for r in a}
 for k,x in hashes.items():assert sha(P('dyn')/k/'samples.npz')==x
 (here/'report/input_sha.json').write_text(json.dumps(hashes,indent=1))
def stage():
 validate()
 p=original();p.update({'src/neural.py':here/'src/neural.py','input_sha.json':here/'report/input_sha.json'})
 h=deliver(p);(here/'report/delivery.json').write_text(json.dumps(h,indent=1))
def start_model(k,what):
 assert k in keys and what in ['check','train','replay']
 print(time.ctime(),k,what,flush=True)
 body=cmd+f"\nkey={k!r};mode={what!r}\n"+r"""
d=out/'training'
log=d/(key+'-'+mode+'.log')
assert not [p for p in psutil.process_iter() if p.name().lower().startswith(('engine_win64','starter_win64'))]
if mode=='train':assert not (d/'results'/key).exists(),key
if mode=='train' and log.exists():raise RuntimeError('inspect prior dispatch')
assert shutil.disk_usage('C:/').free>10*2**30
def gpu_free():
 return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).splitlines()[0])
for _ in range(90):
 if gpu_free()>=3200 and psutil.virtual_memory().available>1.2*2**30:break
 time.sleep(2)
assert gpu_free()>=3200 and psutil.virtual_memory().available>1.2*2**30,psutil.virtual_memory()
with log.open('xb' if mode=='train' else 'ab')as f:
 code=subprocess.run([sys.executable,'-B','-u','src/neural.py',key,mode],cwd=d,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONUTF8':'1'}).returncode
print(json.dumps(dict(rc=code,tail=log.read_text('utf-8',errors='replace')[-1700:])))
"""
 r=json.loads(pc(body,wait=3600).splitlines()[-1])
 print(time.ctime(),r['rc'],r['tail'][-240:] if r['rc']==0 else r['tail'],flush=True)
 if r['rc']:raise ValueError(r['tail'])
def retrieve(k):
 # Read only finished training outputs and logs, verify an exact copy.
 base=here/'results'/k;base.mkdir(parents=True,exist_ok=True)
 script=cmd+f"\nkey={k!r}\n"+r"""
folder=out/'training';d=folder/'results'/key
assert (d/'metrics.json').exists()
paths=list(d.glob('*'))+list(folder.glob(key+'-*.log'))
print(json.dumps({str(p.relative_to(folder)).replace(chr(92),'/'):sha(p)for p in paths}))
"""
 listing=json.loads(pc(script))
 for name,h in listing.items():
  p=base/P(name).name
  if not p.exists():
   remote=cmd+f"\np=out/'training'/{name!r}\nprint(base64.b64encode(p.read_bytes()).decode())"
   b=base64.b64decode(pc(remote,wait=300))
   assert hashlib.sha256(b).hexdigest()==h
   p.write_bytes(b)
  assert sha(p)==h
 assert all((base/n).is_file()for n in ['best.pt','epochs.json','metrics.json','replay.json'])
 info=get(base/'metrics.json');replay=get(base/'replay.json')
 for test,met in info['test'].items():
  z=np.load(base/(test+'.npz'));y=np.load(here/'dyn'/test/'samples.npz')['u']
  assert np.array_equal(z['truth'],y)
  assert np.isfinite(z['pred']).all() and replay[test]['rel']<1.e-4
  n=2772 if test[2]=='1'else 2914
  assert abs(np.linalg.norm((z['pred']-y)[:,:n])/np.linalg.norm(y[:,:n])-met['relL2'])<2.e-5
 (base/'recovered.json').write_text(json.dumps(listing,indent=1))
 print('RECOVERED',k,info['selected'],info['train_s'],info['peak_gpu_MiB'],flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--retrieve':
  retrieve(sys.argv[2]);sys.exit()
 if len(sys.argv)>1 and sys.argv[1]=='--wait':
  while not ready():time.sleep(7)
 stage()
 for k in (sys.argv[2:] if len(sys.argv)>2 else keys):
  try:
   for mode in ['check','train','replay']:start_model(k,mode)
   retrieve(k)
  except Exception:
   print('HOLD',k,flush=True);traceback.print_exc()

