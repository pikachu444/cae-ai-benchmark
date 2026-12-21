from context import *
from collections import Counter
import statistics as stats
root=V/'out/audit_budget'
cfg=rd('conf/protocol_v3.json');base=cfg['base']
def budget():
 data=[]
 for a in rows(REP/'dynamic_verified.csv'):
  ex,m=a['example'],a['model'];p=source(a)/'run.json';r=rd(p)
  assert sha(p)==a['run_sha256'] and r['samples']<=r['steps']*r['batch_size']
  n=r['samples']
  data.append(dict(ex=ex,model=m,v1_steps=r['steps'],v1_batch=r['batch_size'],v1_samples=n,v1_slots=r['batch_size']*r['steps'],v1_stop=r['stopped_by'],pilot_batch=4,old_cap_steps=4800,old_cap_samples=19200,fewer_4800=n>19200,physics_reduced=not m.startswith('crashtral')and n>19200,new_cap_steps=base['cap'],new_cap_samples=base['cap']*4,fewer_new=n>base['cap']*4,seed_schedule='41,73,103 planned' if ex in ['E02','E06','E10']else '41',preaudit_seed_design=3 if ex in ['E04','E08'] and m!='meshgraphnet_ar' else '',evidence=str(p),digest=sha(p)))
 assert len(data)==len({(a['ex'],a['model'])for a in data})==60
 table(root/'full.csv',data)
 paths=list((V/'out/dyn01').rglob('seed*/fit.json'))+list((V/'out/dyn02').rglob('seed*/fit.json'))
 fits=[(p,rd(p))for p in paths];counts=[]
 for name in sorted({a['model'] for a in data}):
  old=[a for a in data if a['model']==name];s=[r['stop']for p,r in fits if p.parents[1].name.endswith('_'+name) and (p.parents[1]/'verified.json').exists()]
  counts.append(dict(model=name,v1_early=sum(a['v1_stop']=='early_stopping'for a in old),v1_time_limit=sum(a['v1_stop']=='max_hours'for a in old),fewer_4800=sum(a['fewer_4800']for a in old),fewer_current=sum(a['fewer_new']for a in old),verified=len(s),step_cap=s.count('step_cap'),early=s.count('early_stopping'),cap_pct=100*s.count('step_cap')/len(s) if s else None))
 table(root/'caps.csv',counts)
 text=['# 동적 학습 예산 감사','', '실제 처리량은 run.json의 samples입니다. 마지막 배치가 작을 때는 step과 배치 크기의 곱보다 작습니다. AR은 창 단위입니다. 4,800과 40,000은 상한까지 갔을 때의 이론상 최대치입니다. 조기 종료 시 실제 처리량을 따로 기록합니다.','',
 '감사 전 E04·E08의 직접 예측은 3시드로 배정했고 Crashtral S/M 각 6회의 회수를 확인했습니다. 나머지는 1시드부터 시작하며 E02·E06·E10만 3시드 예정입니다. 새 제출은 모두 정지 상태입니다.','',
 '|예제|모델|1차 step|배치|실제 샘플|4×4,800|감소|4×40,000|','|---|---|---:|---:|---:|---:|---|---:|']
 for a in data:
  flag='감소' if a['fewer_4800'] else ''
  text.append(f"|{a['ex']}|{a['model']}|{a['v1_steps']}|{a['v1_batch']}|{a['v1_samples']}|19200|{flag}|{a['new_cap_samples']}|")
 text+=['','|모델|1차 시간 제한|4,800에서 감소|선행 상한 종료 / 검산|','|---|---:|---:|---:|']
 for a in counts:
  status=f"{a['step_cap']}/{a['verified']}"if a['verified']else '검산 전'
  text.append(f"|{a['model']}|{a['v1_time_limit']}|{a['fewer_4800']}|{status}|")
 (root/'budget.md').write_text('\n'.join(text))
 print(counts)
if __name__=='__main__':
 if not(root/'run.json').exists():record(root,dict(protocol=sha('conf/protocol_v3.json'),inputs=sha(REP/'dynamic_verified.csv')))
 budget()
