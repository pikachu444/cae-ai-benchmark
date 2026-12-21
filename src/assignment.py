if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from context import *
from collections import Counter
ga=rd(V/'conf/fit.json');seed=ga['seeds']
active={k:v for v,x in ga['devices'].items()for k in x}
nextup={k:v for v,x in rd(V/'out/neuralcheck/run.json')['config']['devices'].items()for k in x}
assert not set(active)&set(nextup)
t=[]
for i in range(1,11):
 e='E%02d'%i
 group=[r for r in rows(V/'conf/index.csv')if r['run_id'].startswith(e)]
 sizes=Counter(r['split']for r in group)
 for m in ['meshgraphnet_ar','transolver','geotransolver','figconvunet','crashtral_s','crashtral_m']:
  k=e+':'+m
  if k in active:lane=active[k];phase='D01';condition='submitted'
  elif k in nextup:lane=nextup[k];phase='D02';condition='conditional_dispatch'
  elif m=='meshgraphnet_ar':phase='AR';lane='Kaggle';condition='planned_after_dt_noise_pushforward_check'
  elif e in ('E09','E10')or(m.startswith('crashtral')and e in ('E01','E03','E05','E06','E07')):
   lane='PC';phase='local';condition='planned_check_memory_and_restored_data'
  else:lane='Kaggle';phase='sweep';condition='planned_check_quota_and_staging'
  if i in [9,10] and lane=='Kaggle':condition='planned_requires_private_recovery_overlay_or_reassign_PC'
  for s in seed:t.append(dict(ex=e,model=m,seed=s,device=lane,stage=phase,initial_condition=condition,train=sizes['train'],validation=sizes['val'],test=sizes['test'],index_sha=ga['split_sha']))
assert len(t)==len(set((a['ex'],a['model'],a['seed'])for a in t))==180
path=V/'conf/dynamic_assignment.csv';assert not path.exists()
table(path,t)
print(Counter(r['device']for r in t),Counter(r['stage']for r in t))

