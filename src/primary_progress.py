"""Read-only progress for the locked ledger. Never submits jobs."""
from context import *
import traceback,re,collections
root=V/'out/progress_l2'
ledger=V/'conf/primary.csv';cap=rd(V/'conf/protocol_v3.json')['base']['cap']
expected={(a['ex'],a['model'],int(a['seed'])) for a in rows(ledger)}
assert len(expected)==96 and rd(V/'out/l2_check/ok.json')['ok']
def monitor():
 notes=['### 통일 프로토콜 검사 및 학습 기록','- 학습용 설계만 사용한 코드 검사 통과. E01·E02 MGN-AR 2 ms 잡음·pushforward와 E04 직접 예측을 확인했습니다. out/l2_check/ok.json과 logs/checkl2.log에 기록했습니다.']
 verified=[];seen=set()
 for f in sorted((V/'out/published_metrics').glob('E??/*/verification.json')):
  m=rd(f);assert m['verified'] and m['selection']=='body_relative_l2' and m['sha']==sha(f.parent/'cases.csv')
  runs=rows(f.parent/'runs.csv')
  assert len(runs)==m['seed_count']and m['cap']==sum(a['stop']=='step_cap' for a in runs)
  for a in runs:
   k=(a['ex'],a['model'],int(a['seed']))
   assert k in expected and k not in seen
   seen.add(k)
   verified.append(a)
 notes.append(f'- 신규 96회 중 독립 시험 재검산 {len(seen)}회. D01·D02 선행 30회는 별도 집계합니다.')
 counts=[]
 for name in sorted({b for a,b,c in expected}):
  a=[u for u in verified if u['model']==name];n=len(a)
  tops=sum(u['stop']=='step_cap' for u in a)
  counts.append(dict(model=name,verified=n,cap=tops,early=sum(u['stop']=='early_stopping'for u in a),cap_percent=100*tops/n if n else None))
  if n:notes.append(f'- {name}의 {cap:,} step 상한 종료 {tops}/{n} ({100*tops/n:.1f}%).')
 table(root/'caps.csv',counts)
 if verified:table(root/'verified.csv',verified)
 checks=[('D02',V/'run/dyn02',V/'out/dyn02/verified_all.json')]+[(k,p,V/'out/locked'/k/'checked.json') for p in sorted((V/'run/locked').glob('L*'))for k in [p.name]]
 for tag,path,done in checks:
  if done.exists()or not(path/'accepted.json').exists():continue
  slug=rd(path/'accepted.json')['slug']
  plan=rd(path/'plan.json')['devices'] if tag=='D02' else {lane:[':'.join(pair)]for lane,pair in rd(path/'run.json')['config']['jobs'].items()}
  p=root/(tag+'.json');state=rd(p)if p.exists()else {}
  proc=subprocess.run(['timeout','17','kaggle','kernels','logs','-f',slug],capture_output=True,text=True,errors='replace')
  for line in proc.stdout.splitlines():
   m=re.search(r'(E\d\d) ([a-z_]+) ([0-9]+) ([^ ]+) (\{.*\})',line)
   if not m:continue
   ex,name,seed,lr,raw=m.groups()
   try:v=json.loads(raw)
   except ValueError:continue
   for lane,items in plan.items():
    if ex+':'+name in items and v.get('at','')>state.get(lane,{}).get('at',''):
     state[lane]=dict(ex=ex,model=name,seed=int(seed),rate=float(lr),**v)
  if state:dump(p,state)
  for lane,u in sorted(state.items()):
   stage='학습률 탐색' if u['seed']==412 else '시드 '+str(u['seed'])
   stamp=dt.datetime.fromisoformat(u['at']).astimezone(dt.timezone(dt.timedelta(hours=9))).strftime('%m/%d %H:%M')
   notes.append(f"- 마지막 학습 로그 {stamp} KST. {tag} {lane} {u['ex']} {u['model']} {stage} {u['step']:,} step. 예측 회수 전.")
  if not state:notes.append('- '+tag+' 접수 후 첫 학습 로그 대기.')
 (V/'out/status00b.md').write_text('\n'.join(notes));print(now(),*notes[2:],flush=True)
 return len(seen)
if __name__=='__main__':
 if not(root/'run.json').exists():record(root,dict(ledger=sha(ledger),period_s=240,read_only=True,smoke=sha(V/'out/l2_check/ok.json')))
 while True:
  try:
   if monitor()==96:break
  except Exception:traceback.print_exc()
  time.sleep(240)

