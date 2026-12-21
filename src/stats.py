from context import *
from itertools import combinations
import numpy as np,traceback
d=V/'out/stats'
def ci(a):
 g=np.random.default_rng(7842);s,n=a.shape
 vals=a[g.integers(s,size=(5000,s,1)),g.integers(n,size=(5000,1,n))].mean((1,2))
 return np.quantile(vals,[.025,.975])
def signflip(a):
 # Conditional on the three fixed seeds, whole-cases only.
 b=a.mean(0);n=len(b);assert n<=18
 signs=1.-2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)
 return np.mean(abs(signs@b)>=abs(sum(b))-1e-12)
def calc(proofs):
 text=['### 검산을 마친 3시드 독립 시험','모든 수치는 변형체만 대상으로 계산했습니다. 피크는 저장 시점에서의 최대 변위 크기입니다. 지정점은 변형체 경계 상자 중심에 가장 가까운 절점의 마지막 z 변위입니다. 시점 오차는 저장 간격의 영향을 받습니다.','',
 '|예제·모델|케이스 평균 RMSE mm|노드·시점 가중 mm|피크 MAE mm|피크 시각 MAE ms|지정점 MAE mm|','|---|---:|---:|---:|---:|---:|']
 groups={};summary=[];contrasts=[]
 for p in proofs:
  e,name=p.parent.name.split('_',1);records=sorted(rows(p.parent/'replay.csv'),key=lambda r:(r['seed'],r['case']))
  ix=[(r['seed'],r['case'])for r in records];assert len(set(ix))==len(ix)==rd(p)['n']*3
  a=np.array([float(r['rmse_mm'])for r in records]).reshape(3,-1)
  assert abs(rd(p)['case_mm']-a.mean())<1.e-6
  groups.setdefault(e,{})[name]=(ix,a)
  summaries=[np.mean([abs(float(r[k]))for r in records])for k in ('peak_error_mm','peak_time_error_ms','probe_z_error_mm','gpu_s','test_inference_s')]
  summary.append(dict(example=e,name=name,sha=sha(p),**rd(p),peak_mae_mm=summaries[0],t_mae_ms=summaries[1],probe_mae_mm=summaries[2],mean_fit_s=summaries[3],test_s=summaries[4],max_gpu_mib=max(float(r['gpu_MiB'])for r in records)))
  text+=['|'+e+' '+name+'|'+'|'.join(f'{v:.4f}' for v in (a.mean(),rd(p)['pooled_mm'],*summaries[:3]))+'|']
 for e,m in groups.items():
  block=[]
  for l,r in combinations(sorted(m),2):
   assert m[l][0]==m[r][0]
   x=m[l][1]-m[r][1];left,right=ci(x)
   block.append(dict(example=e,left=l,right=r,mean_diff_mm=x.mean(),lo=left,hi=right,paired_signflip_p=signflip(x)))
  if not block:continue
  last=0
  for i,row in enumerate(sorted(block,key=lambda z:z['paired_signflip_p'])):
   # Prespecified family of 15 contrasts for six neural configurations.
   last=max(last,min(1,row['paired_signflip_p']*(15-i)))
   row.update(holm_p=last);contrasts.append(row)
   text.append(f"\n- {e} {row['left']} − {row['right']} RMSE 차이 {row['mean_diff_mm']:+.4f} mm, 케이스·시드 쌍 부트스트랩 95% 구간 [{row['lo']:+.4f}, {row['hi']:+.4f}]. 세 시드를 고정한 케이스 단위 부호 순열의 잠정 Holm p값 {last:.4f}.")
 table(d/'models.csv',summary)
 if contrasts:table(d/'paired.csv',contrasts)
 (V/'out/status10.md').write_text('\n'.join(text))
 print(now(),len(summary),len(contrasts),flush=True)
if __name__=='__main__':
 if not(d/'run.json').exists():record(d,dict(bootstrap=5000,seed=7842,pairs=15,family='within example, RMSE only',batches=['dyn01','dyn02']))
 prev=[]
 while True:
  proofs=sorted((V/'out').glob('dyn0[12]/**/verified.json'))
  if proofs!=prev:
   try:calc(proofs);prev=proofs
   except Exception:traceback.print_exc()
  if len(prev)==10:break
  time.sleep(120)
