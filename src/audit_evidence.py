"""Generate only diagnostic tables from observed artifacts. Exclude all from ranks."""
from context import *
import statistics
from collections import defaultdict
import math
from itertools import product
out=V/'out'
dest=out/'audit_evidence'
def write():
 cfg=rd(V/'conf/protocol_v3.json');assert cfg['hold']
 inputs=[out/'diagnose_audit/controls.csv',out/'diagnose/controls.csv',out/'audit_budget/full.csv',out/'audit_budget/caps.csv',out/'armadillo_probe/comparison.csv',V/'logs/unit3.log',V/'run/audit_hold/laptop_materials.json']
 assert rd(out/'armadillo_probe/checked.json')['sha']==sha(inputs[4])
 record(dest,dict(inputs={p.name+str(i):sha(p) for i,p in enumerate(inputs)},spec=sha(V/'conf/protocol_v3.json'),preaudit=sha(V/'conf/preaudit_v3.json')))
 v=defaultdict(dict)
 for a in rows(inputs[0])+rows(inputs[1]):
  k=(a['example'],a['model'][-1].upper())
  assert a['control']not in v[k] and math.isclose(float(a['weighted']),sum(float(a[x])for x in 'xyz')/3+float(a['vm'])+float(a['pe']),abs_tol=1.e-6)
  v[k][a['control']]=float(a['weighted'])
 assert len(v)==20 and all(len(x)==3 for x in v.values())
 a=['### 회전 초기화 대조','- 1차 설정·통계와 난수 42로 다시 초기화한 가중치입니다. 예제당 학습 설계 8건의 중간과 마지막 시점입니다. 무차원 초기 손실이며 수렴한 모델의 예측값과 구분합니다. 표 순서는 원래 회전, 0.01배, 회전 제거입니다.','','|예제|S|M|','|---|---|---|']
 control=[]
 for e in ['E03','E07','E09','E01','E02','E05','E06','E10','E04','E08']:
  cells=[]
  for size in 'SM':
   z=v[e,size];control.append(dict(example=e,size=size,**z,delta_percent=(z['rot1pct']/z['raw']-1)*100))
   cells.append(' / '.join(f'{z[t]:.4f}'for t in ['raw','rot1pct','no_rot']))
  a.append('|'+e+'|'+'|'.join(cells)+'|')
 table(dest/'rotation.csv',control)
 a+=['','- E06 S에서 0.01배가 소폭 악화됐습니다. 일괄 개선으로 판단하지 않습니다. 0.01배는 7012fbc의 진단 대조로 보관합니다. 감사판은 변위 척도와 회전 반경의 비율을 라디안으로 변환합니다.']
 pilot=[]
 for f in sorted((out/'dyn01').rglob('seed*/train.jsonl')):
  vals={a['step']:a['val_mm']for a in map(json.loads,f.read_text().splitlines())if 'val_mm'in a}
  k=min(vals,key=vals.get)
  pilot.append(dict(example_model=f.parent.parent.name,seed=f.parent.name,rmse400=vals[400],rmse1600=vals[1600],best=vals[k],best_step=k,ratio400=vals[400]/vals[k],ratio1600=vals[1600]/vals[k],source=sha(f)))
 assert len(pilot)==12
 table(dest/'lr_history.csv',pilot)
 median=lambda k:statistics.median(x[k]for x in pilot)
 cnt=rows(inputs[2]);assert len(cnt)==60
 smaller=sum(x['physics_reduced']=='True'for x in cnt);mx=max(int(x['v1_samples'])for x in cnt)
 a+=['','### 학습량 점검',f"- 4×4,800에서 PhysicsNeMo 동적 40조합 중 {smaller}개의 샘플 수가 줄어듭니다. 최대 실측은 {mx:,}개입니다. 새 상한 4×40,000은 160,000개입니다. 실제 조기 종료율 90%는 미확인입니다.",
 f"- 선행 12회의 최저 검증 RMSE 대비 400 step 비율 중앙값은 {median('ratio400'):.2f}배, 1,600 step은 {median('ratio1600'):.2f}배입니다. 최저 시점은 {min(z['best_step'] for z in pilot):,}~{max(z['best_step'] for z in pilot):,}입니다. 학습률별 장기 순위 일치까지 입증하지 않았습니다.",
 '- E07 M의 실제 표본은 21,504개입니다. 224×102는 22,848개로 빈 배치 공간도 포함합니다. 1,600×102는 163,200개, 1,428×16은 22,848개입니다. 실제 1차와 동수라면 1,344×16입니다. 두 통제 학습은 정지 지시에 따라 미실행입니다.']
 probe=rows(inputs[4]); assert len(probe)==6
 a+=['','### Crashtral 감사용 CPU 대조','- 동일 초기화와 입력, 각 조건 2회 갱신, 배치 4, 설계당 중간과 마지막 정규 시점 두 개입니다. 변형체 검증 상대 L2의 케이스 평균입니다. 3항에서 잔차와 상대변위 항만 끈 뒤 5항과 대조했습니다. 신경망 본학습·독립 시험·순위 집계에 쓰지 않습니다.','','|예제|크기|검증 설계|3항 %|5항 %|차이 %p|','|---|---|---:|---:|---:|---:|']
 for q in probe:
  for key in ('three','five'):
   f=out/'armadillo_probe'/(q['ex']+'_'+q['size']+'_'+key)
   r=rd(f/'result.json');run=rd(f/'run.json')
   assert run['config']['protocol']==sha(V/'run/audit_hold/probe_protocol.json')
   assert run['config']['optimizer_steps']==2 and len(r['train'])==2
   assert {s['case']for s in r['cases']}=={i['run_id']for i in rows(V/'conf/index.csv')if i['split']=='val' and i['run_id'].startswith(q['ex']+'_')}
   assert math.isclose(statistics.mean(k['rel_pct']for k in r['cases']),float(q[key]))
  a.append(f"|{q['ex']}|{q['size']}|{q['designs']}|{float(q['three']):.2f}|{float(q['five']):.2f}|{float(q['delta_pp']):+.2f}|")
 a+=['','- 6개 모두 5항의 초기 검증 오차가 컸습니다. 두 번의 갱신은 준비 구간에 있어 수렴 시점의 손실 효과를 판정할 수 없습니다. 코드 보존, 본 비교 적용 보류입니다.','- 근거는 Phase01/v2/out/audit_evidence, out/audit_budget/full.csv, out/armadillo_probe, src/armadillo, logs/unit3.log입니다.']
 (dest/'audit.md').write_text('\n'.join(a))
 (out/'status36.md').write_text('\n'.join(a))
if __name__=='__main__':write()
