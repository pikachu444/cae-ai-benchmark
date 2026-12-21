from context import *
from protocol import freeze,models
from itertools import combinations
from collections import defaultdict
import math,numpy as np,zarr,traceback
root=V/'out/pilot_cases'
def ci(v):
 a=np.asarray(v);n=len(a);ix=np.random.default_rng(7842).integers(n,size=(5000,n))
 lo,hi=np.quantile(a[ix].mean(1),[.025,.975])
 return dict(v=float(a.mean()),lo=float(lo),hi=float(hi))
def calc(p):
 e,name=p.parent.name.split('_',1);ds=p.parent
 from collections import Counter
 idx={x['run_id']:x for x in rows(V/'conf/index.csv')if x['split']=='test'and x['run_id'].startswith(e)}
 assert len(idx)==rd(p)['n']
 out=root/(e+'_'+name);out.mkdir(exist_ok=True)
 if (out/'summary.json').exists():return rd(out/'summary.json')
 cases=[];byseed=[];stops=[]
 for seed in [41,73,103]:
  f=ds/f'seed{seed}/fit.json';stops.append(rd(f)['stop'])
 for case,info in sorted(idx.items()):
  g=zarr.open_group(str(COMP/'work/dynamic'/info['example']/(case+'.zarr')),mode='r')
  truth=g['fields/displacement'][1:];ts=g['time'][1:]
  n=len(ts)-int(len(ts)>1 and ts[-1]-ts[-2]<.055)
  mask=~np.isin(g['mesh/node_part'][:],[part['id']for part in g.attrs['parts']if part['rigid']])
  y=truth[:n,mask].astype('f8');den=float((y**2).sum());assert den>0
  for seed in (41,73,103):
   f=ds/f'seed{seed}'/(case+'.npz')
   with np.load(f)as a:
    assert np.array_equal(a['times_ms'],ts) and np.array_equal(a['body'],mask)
    pred=a['pred_mm'][:n,mask].astype('f8')
   sse=float(np.square(y-pred).sum())
   byseed.append(dict(case=case,seed=seed,n=y.size,frames=n,tail=len(ts)-n,sse=sse,den=den,rmse_mm=math.sqrt(sse/y.size),rel_pct=100*math.sqrt(sse/den)))
  cases.append(dict(case=case,**{key:np.mean([a[key]for a in byseed[-3:]])for key in ['rmse_mm','rel_pct']}))
 table(out/'per_seed.csv',byseed);table(out/'per_case.csv',cases)
 s=dict(ex=e,model=name,selection='legacy RMSE',proof=sha(p),cases=len(cases),n_seed=3,cap=stops.count('step_cap'),early=stops.count('early_stopping'),**{key:ci([r[key]for r in cases])for key in ('rmse_mm','rel_pct')})
 dump(out/'summary.json',s);print(now(),s,flush=True);return s
def build():
 proofs=sorted((V/'out').glob('dyn0[12]/**/verified.json'))
 a=[calc(p) for p in proofs]
 locks=freeze()
 for k,lr in locks.items():
  p=root/(k+'_rate.json')
  evidence={str(x):sha(x)for x in (V/'out').glob('dyn0[12]/**/selection.json')if x.parent.name.endswith('_'+k)}
  if not p.exists():dump(p,dict(rate=lr,proofs=evidence,commit=commit(),at=now()))
  assert rd(p)['rate']==lr
 msg=['### 대표 예제 선행 실험 · RMSE로 선택한 가중치','- 시드별 오차를 설계 안에서 평균한 뒤 설계만 5,000회 재표본했습니다. 마지막 0.05 ms 근접 프레임을 제외했습니다. 신규 상대 L2 선택 결과와 분리합니다.','- 확정 학습률 '+', '.join(k+' '+str(x)for k,x in locks.items())+'.','', '|예제|모델|설계|변형체 상대 L2 % [95% CI]|변형체 RMSE mm [95% CI]|상한 도달|','|---|---|---:|---:|---:|---:|']
 def fmt(x):return f"{x['v']:.4f} [{x['lo']:.4f}–{x['hi']:.4f}]"
 pairs=[];caps=[]
 for e in ('E04','E08'):
  grp={}
  for m in models[1:]:
   s=next((t for t in a if t['ex']==e and t['model']==m),None)
   if not s:msg.append(f'|{e}|{m}|—|회수 전|회수 전|미확정|');continue
   grp[m]=rows(root/(e+'_'+m)/'per_case.csv')
   msg.append(f"|{e}|{m}|{s['cases']}|{fmt(s['rel_pct'])}|{fmt(s['rmse_mm'])}|{s['cap']}/3"+(' †' if s['cap'] else '')+'|')
  for x,y in combinations(sorted(grp),2):
   assert [r['case']for r in grp[x]]==[r['case']for r in grp[y]]
   for metric in ('rel_pct','rmse_mm'):
    deltas=np.array([float(a[metric])-float(b[metric])for a,b in zip(grp[x],grp[y])])
    pairs.append(dict(ex=e,left=x,right=y,metric=metric,**ci(deltas)))
 for m in models[1:]:
  z=[b for b in a if b['model']==m];n=sum(q['n_seed']for q in z);cap=sum(q['cap']for q in z)
  caps.append(dict(model=m,verified=n,step_cap=cap,early=sum(q['early']for q in z),pct=100*cap/n if n else None))
 table(root/'caps.csv',caps)
 if pairs:table(root/'paired.csv',pairs)
 msg+=['','† 예산 상한 종료. 모델별 집계는 '+', '.join(c['model']+' '+str(c['step_cap'])+'/'+str(c['verified'])for c in caps if c['verified'])+'입니다.']
 (V/'out/status16.md').write_text('\n'.join(msg))
 return len(a)
if __name__=='__main__':
 if not(root/'run.json').exists():record(root,dict(mode='case bootstrap average within case',seed=7842,reps=5000,drop_shorter_than_ms=.055,selection='legacy RMSE',protocol=sha(V/'conf/protocol_v3.json')))
 prev=-1
 while True:
  try:
   n=len(list((V/'out').glob('dyn0[12]/**/verified.json')))
   if n!=prev:prev=build()
   if prev==10:break
  except Exception:traceback.print_exc()
  time.sleep(150)
