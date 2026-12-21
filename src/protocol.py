"""Generate the leader-approved seed ledger and enforce a two-design-family validation-only pilot."""
if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from context import *
import math
from collections import Counter,defaultdict
from statistics import mean
models=['meshgraphnet_ar','transolver','geotransolver','figconvunet','crashtral_s','crashtral_m']
ar=models[0]
main={2,6,10}
def seeds(e):return [41,73,103] if int(e[1:]) in main else [41]
def assignment(e,m):
 if m==ar:return 'Kaggle' if e in ('E09','E10')else 'PC'
 if e in ('E04','E08'):return 'PC'if e=='E04'and m.startswith('crashtral') else 'Kaggle'
 if e=='E09' or (m.startswith('crashtral') and e!='E10'):return 'PC'
 return 'Kaggle'
def preset(e,m):
 return dict(ar_noise_std=.01 if m==ar and e in ('E01','E02')else 0.,ar_pushforward=m==ar and e in ('E01','E02'),ar_frame_stride=4,rollout_steps=2)
def choose(records):
 assert set(records)=={'E04','E08'}
 scaled=[]
 for k in ('E04','E08'):
  vals={float(lr):float(v) for v,lr in records[k]['scores']}
  assert sorted(vals)==rd(V/'conf/fit.json')['pilot_lr'] and all(math.isfinite(v)and v>0 for v in vals.values())
  scaled.append({a:b/min(vals.values()) for a,b in vals.items()})
 return min(scaled[0],key=lambda lr:(sum(math.log(s[lr])for s in scaled),lr))
def freeze():
 result={ar:0.0002}
 for model in models[1:]:
  rec={}
  for i in (1,2):
   for p in (V/f'out/dyn{i:02d}').rglob('selection.json'):
    ex,m=p.parent.name.split('_',1)
    if m!=model:continue
    assert ex in ('E04','E08') and ex not in rec
    if (p.parent/'done.json').exists():assert sha(p)==rd(p.parent/'done.json')['files']['selection.json']
    rec[ex]=rd(p)
  if len(rec)==2:result[model]=choose(rec)
 return result
def make():
 g=rd(V/'conf/fit.json')
 assert g['split_sha']==sha(V/'conf/index.csv')
 pred={};evidence=[]
 for a in rows(REP/'dynamic_verified.csv'):
  model=a['model'];e=a['example'];prev=rd(source(a)/'run.json')
  cost=float(a['seconds'])/prev['steps']*4/prev['batch_size']
  if model=='transolver':cost*=2.4
  if e in ('E04','E08')and model in ('crashtral_s','crashtral_m'):
   cost={('E04','crashtral_m'):.1052,('E04','crashtral_s'):.0634,('E08','crashtral_m'):.07944,('E08','crashtral_s'):.04735}[e,model]
  if model=='transolver'and e in ('E04','E08'):cost=(236 if e=='E04'else 177.28)/400
  pred[e,model]=cost
  evidence.append(dict(example=e,model=model,prev=a['run_sha256'],seconds_per_step=cost))
 t=[];supp=[]
 for i in range(1,11):
  e=f'E{i:02d}'
  for m in models:
   pilot=i in (4,8)and m!=ar
   for seed in ([41,73,103]if pilot else seeds(e)):
    tag='D01' if pilot and m.startswith('crashtral')else ('D02'if pilot else 'new')
    role='primary'if seed in seeds(e)else 'prior_extra'
    n=3200 if role=='primary' else 4800
    row=dict(ex=e,model=m,seed=seed,device=assignment(e,m),stage='L2' if role=='primary' else tag,prior=tag,role=role,steps_est=n,seconds_step=pred[e,m],gpu_h=pred[e,m]*n/3600,search_h=0.,upper_h=pred[e,m]*4800/3600,split_sha=g['split_sha'],**preset(e,m))
    (t if role=='primary'else supp).append(row)
 assert (len(t),len(supp))==(96,20)
 assert len({(x['ex'],x['model'],x['seed'])for x in t+supp})==116
 for e in ['E%02d'%i for i in range(1,11)]:
  for m in models:assert [v['seed']for v in t if (v['model'],v['ex'])==(m,e)]==seeds(e)
 config=dict(base=dict(g,selection='case_mean_deformable_relative_l2_pct',val_frames='all',tail_spacing_ms=.055),primary_seeds={e:seeds(e) for e,m in pred},pilot_examples=['E04','E08'],choose='min geometric mean of validation RMSE ratios to per-example minimum',uncertainty='average seeds per case then paired resampling cases 5000 rng 7842',ar_fixed_lr=.0002,ar_intervention_examples=['E01','E02'],ar_noise_std=.01,ar_pushforward=True,ar_tuning_rounds=1)
 for n,v in [('protocol_v3.json',config)]:dump(V/'conf'/n,v)
 table(V/'conf/primary.csv',t);table(V/'conf/previous_extra.csv',supp)
 r=V/'out/protocol_L2'
 record(r,dict(settings=sha(V/'conf/protocol_v3.json'),ledger=sha(V/'conf/primary.csv'),extra=sha(V/'conf/previous_extra.csv'),sources=sha(REP/'dynamic_verified.csv')))
 table(r/'timing.csv',evidence)
 budget={}
 for device in ['PC','Kaggle','total']:
  z=[x for x in t+supp if device in (x['device'],'total')]
  z=z+[dict(x,role='prior_extra',stage=x['prior'],search_h=x['seconds_step']/3,gpu_h=x['upper_h']) for x in z if x['role']=='primary'and x['prior'] in ('D01','D02')]
  budget[device]=dict(n=sum(x['role']=='primary'for x in z),prior_extra=sum(x['role']!='primary'for x in z),main=sum(x['gpu_h']for x in z if x['role']=='primary'),supp=sum(x['gpu_h']for x in z if x['role']!='primary'),search=sum(x['search_h']for x in z),new_96=sum(x['gpu_h']for x in z if x['stage']=='L2'),total=sum(x['gpu_h']+x['search_h']for x in z),at_cap=sum(x['upper_h']+x['search_h']for x in z))
 table(V/'conf/pilot_archive.csv',[dict(x,role='prior_only',stage=x['prior'],steps_est=4800,search_h=x['seconds_step']/3 if x['seed']==41 else 0,gpu_h=x['upper_h']) for x in t+supp if x['prior']!='new'])
 print(budget);dump(r/'budget.json',budget)
if __name__=='__main__':make()
