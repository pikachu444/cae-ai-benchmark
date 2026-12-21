from context import *
from protocol import seeds,preset,assignment,ar
import io,zipfile,math,numpy as np,zarr
from case_summary import ci
r=V/'out/locked'
plans=V/'run/locked'
idx=rows(V/'conf/index.csv')
ledger=rows(V/'conf/primary.csv')
def subplan(e,name,lane):
 device='PC' if lane=='PC' else 'Kaggle'
 matches=[a for a in ledger if a['ex']==e and a['model']==name]
 assert assignment(e,name)==device and all(a['device']==device for a in matches)
 assert sorted(int(a['seed'])for a in matches)==seeds(e)
 lock=V/'out/pilot_cases'/(name+'_rate.json')
 lr=rd(lock)
 if name!=ar:
  assert len(lr['proofs'])==2 and all(sha(k)==h for k,h in lr['proofs'].items())
 base=rd(V/'conf/protocol_v3.json')['base']
 c=dict(base,example=e,model=name,devices={lane:[e+':'+name]},locked_lr=lr['rate'],lr_proof=sha(lock),seeds=seeds(e),commit=commit(),fit_sha=sha(V/'src/fit_l2.py'),core_sha=sha(V/'src/l2_core.py'),ledger_sha=sha(V/'conf/primary.csv'),cache_ram=e!='E10' or device=='Kaggle',**preset(e,name))
 assert c['split_sha']==sha(V/'conf/index.csv')
 return c
def bundle(d,jobs):
 d.mkdir(parents=True,exist_ok=False)
 lib=COMP/'work/src632/src'
 files=sorted(f for f in (lib/'crashbench').rglob('*.py')if f.relative_to(lib).parts[1]in ('__init__.py','train','data','models'))
 configs={}
 with zipfile.ZipFile(d/'code.zip','x',compression=8)as z:
  for f in files:z.write(f,str(f.relative_to(lib)))
  for lane,(e,m)in jobs.items():
   c=subplan(e,m,lane);c['library']={str(f.relative_to(lib)):sha(f)for f in files}
   configs[lane]=c
   dump(d/lane/'plan.json',c)
   for f,n in [(V/'src/fit_l2.py','fit.py'),(V/'src/l2_core.py','l2_core.py'),(V/'conf/index.csv','index.csv'),(d/lane/'plan.json','plan.json')]:
    z.write(f,lane+'/'+n)
 with zipfile.ZipFile(d/'code.zip')as z:
  assert z.testzip()==None
  for f in z.namelist():
   if f.endswith('.py'):compile(z.read(f),f,'exec')
 record(d,dict(jobs=jobs,commit=commit(),code=sha(d/'code.zip'),configs={k:sha(d/k/'plan.json')for k in jobs},selection='body_relative_l2'))
 return configs
def verify(d,plan,tag):
 from l2_core import indices,bodymask
 import torch
 e=plan['example'];m=plan['model'];assert d.name==e+'_'+m
 if (d/'verified.json').exists():return rd(d/'verified.json')
 for f,h in rd(d/'done.json')['files'].items():
  assert (d/f).resolve().is_relative_to(d.resolve()) and sha(d/f)==h
 expected={a['run_id']:a for a in idx if a['split']=='test'and a['run_id'].startswith(e+'_')}
 x=[];fitrows=[]
 for seed in seeds(e):
  folder=d/('seed%d'%seed);run=rd(folder/'fit.json');q=run['config']
  assert run['commit']==plan['commit']and q['plan']==plan and q['lr']==plan['locked_lr']and q['seed']==seed
  assert hashlib.sha256(json.dumps(q,sort_keys=True,allow_nan=False,default=str).encode()).hexdigest()==run['config_sha256']
  assert sha(folder/'best.pt')==run['model_sha'] and plan['min_steps']<=run['steps']<=plan['cap']
  trace=[json.loads(l)for l in (folder/'train.jsonl').read_text().splitlines()]
  best=min((a['val_rel_pct'],a['step'])for a in trace if 'val_rel_pct'in a)
  assert best==(run['best_rel_pct'],run['best_step'])
  test=rd(folder/'test.json')
  assert len(test['cases'])==len(expected) and {a['id']for a in test['cases']}==set(expected)
  for row in test['cases']:
   k=row['id'];f=expected[k]['example']+'/'+k+'.zarr'
   source=next(p/f for p in (V/'out/sweep/reference',COMP/'work/dynamic',V/'out/recovery/data')if(p/f/'.verified').exists())
   g=zarr.open_group(str(source),mode='r')
   j=indices(torch.tensor(g['time'][:]),m==ar)
   mask=~np.isin(g['mesh/node_part'][:],[p['id']for p in g.attrs['parts']if p['rigid']])
   with np.load(folder/(k+'.npz'))as z:
    assert np.array_equal(z['body'],mask)and np.array_equal(z['times_ms'],g['time'][:][j])
    y=g['fields/displacement'][:][j][:,mask].astype('f8')
    delta=z['pred_mm'][:,mask].astype('f8')-y
    rel=100*np.linalg.norm(delta)/np.linalg.norm(y)
    assert abs(rel-row['rel_pct'])<1.e-5 and np.isfinite(rel)
    if m==ar:
     assert abs(100*np.linalg.norm(z['one_mm'][:,mask]-y)/np.linalg.norm(y)-row['one_step']['rel_pct'])<1.e-5
   x.append(dict(case=k,seed=seed,stop=run['stop'],n=y.size,sse=float(np.square(delta).sum()),rel_pct=float(rel),rmse_mm=float(np.sqrt(np.mean(delta**2))),peak_mm=row['pred']['peak_mm']-row['fe']['peak_mm'],peak_ms=row['pred']['time_ms']-row['fe']['time_ms'],probe_z_mm=row['pred']['probe_z_mm']-row['fe']['probe_z_mm']))
  fitrows.append(dict(ex=e,model=m,seed=seed,tag=tag,train_s=run['seconds'],gpu=run['gpu'],peak_MiB=run['peak_MiB'],params=run['params'],steps=run['steps'],stop=run['stop'],best_step=run['best_step'],inference_s=test['inference_s']/len(expected)))
 vals=[np.mean([b['rel_pct']for b in x if b['case']==k])for k in sorted(expected)]
 result=dict(example=e,model=m,verified=True,version='v2',selection='body_relative_l2',unit='%',test=len(expected),seed_count=len(seeds(e)),rel_pct=ci(vals),cap=sum(q['stop']=='step_cap'for q in fitrows),source=str(d),plan_hash=plan['ledger_sha'],commit=plan['commit'])
 loc=V/'out/published_metrics'/e/m
 loc.mkdir(exist_ok=False,parents=True)
 table(loc/'cases.csv',x);table(loc/'runs.csv',fitrows)
 result.update(sha=sha(loc/'cases.csv'));dump(loc/'verification.json',result);dump(d/'verified.json',result)
 return result
