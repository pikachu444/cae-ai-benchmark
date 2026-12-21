from context import *
import traceback,numpy as np
from crashbench.sims.examples import EXAMPLES
from hidennbench.impact_data import parse_deck
root=V/'out/unseen'
sources=H/'src/hidennbench/solvers'
def make():
 from pc_link import pc
 lock=root/'lock.json'
 toolchain=json.loads(pc("""ex=P('C:/SourceCodes/.tools/opencourant-20261011/win64/OpenCourant/exec')
print(json.dumps({p.name:sha(p)for p in [ex/'engine_win64.exe',ex/'starter_win64.exe',s/'run_opencourant.ps1',s/'pilot.py',s/'qc.py',s/'to_zarr.py']}))"""))
 assert toolchain['engine_win64.exe']=='7530cba04c5e73fa93167496d5e11476318084c84fff9c6b0dfccc35267a81a9'
 files=[sources/'impact_assembly.cpp',sources/'impact_shell.cpp',H/'examples/common_impact.py',H/'examples/common_assembly.py',H/'src/hidennbench/impact_data.py',H/'src/hidennbench/shell_patch.py']
 flags=['g++','-fPIC','-shared','-O3','-std=c++17']
 cfg=dict(fe=toolchain,solver_src={f.name:sha(f)for f in files},step_ms=.00013,compiler=flags,compiler_version=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],metric='body all frames >0 RMSE mm and peak and timing',limits=rd(V/'out/qc/run.json')['config']['limits_lt'],generator='632aeea700505799b02a6df6f476af610f9900a3',seed=24122107)
 lib=root/'v2.so'
 if not (root/'run.json').exists():record(root,cfg)
 assert rd(root/'run.json')['config']==cfg and not lock.exists()
 if not lib.exists():subprocess.run(flags+[str(files[0]),'-o',str(lib)],check=True)
 rng=np.random.default_rng(cfg['seed'])
 ans=[]
 for e in 'E04 E08 E01 E02 E03 E05 E06 E07 E09 E10'.split():
  model=EXAMPLES[e];ranges=model.param_space.ranges
  prior=[json.loads(r['params'])for r in rows(V/'conf/index.csv')if r['run_id'].startswith(e)]
  for i in range(3 if e in ('E04','E08')else 1):
   k=e+'_%04d'%(9001+i)
   params={n:round(float(rng.uniform(.85*lo+.15*hi,.15*lo+.85*hi)),6)for n,(lo,hi)in ranges.items()}
   if e=='E02':params['angle']=22.731
   if e=='E07':params['offset']=.4
   assert not any(all(abs(old[n]-params[n])<1e-5 for n in params)for old in prior)
   deck=root/k/(k+'.k')
   if not deck.exists():model.generate(dict(params,run_id=k),root/k)
   m=rd(deck.with_suffix('.json'));a=parse_deck(deck.read_bytes(),m);assert all(m['params'][n]==p for n,p in params.items())
   ans.append(dict(id=k,deck=sha(deck),json=sha(deck.with_suffix('.json')),params=params,code=commit(),config_sha256=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()))
   print(k,m['nodes'],flush=True)
 dump(lock,dict(locked=now(),lib=sha(lib),settings=cfg,designs=ans));print('sealed',sha(lock))
if __name__=='__main__':make()
