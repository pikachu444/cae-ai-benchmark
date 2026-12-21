"""Observe the v2 queues. No submission, solver, or training access."""
from pc_link import *
import re,traceback,shutil
root=V/'out/activity'
def show():
 assignments=rows(V/'conf/dynamic_assignment.csv')
 expected={(a['ex'],a['model'],int(a['seed'])) for a in assignments}
 counts=set();summaries=[];pending=[]
 for key in ['dyn%02d'%i for i in range(1,6)]+['local%02d'%i for i in range(1,21)]:
  folder=V/'run'/key
  plan=rd(folder/'plan.json')
  for pair in sum(plan['devices'].values(),[]):
   e,m=pair.split(':')
   for seed in plan['seeds']:
    assert (e,m,seed)in expected and (e,m,seed)not in counts
    counts.add((e,m,seed))
  for proof in (V/'out'/key).rglob('verified.json'):
   r=rd(proof);assert r['seeds']==3
   summaries.append(dict(key=key,pair=proof.parent.name,proof=sha(proof),commit=plan['commit'],settings=sha(folder/'plan.json'),**r))
  if key.startswith('local') and (V/'out'/key/'attempt.json').exists()and not list((V/'out'/key).rglob('verified.json')):pending.append(key)
 assert len(counts)==150 and len(expected)==180 and {m for e,m,s in expected-counts}=={'meshgraphnet_ar'}
 assert len(summaries)==len({a['pair']for a in summaries})
 if summaries:table(root/'verified.csv',summaries)
 msg=['### 실행 기록 요약',f'- 1차 동적 재학습 180회 중 시험 예측과 검산까지 확인한 수는 {len(summaries)*3}회입니다. 학습률 탐색, 기존 가중치 재전개와 대기 작업은 제외했습니다.']
 if pending:
  key=pending[0]
  try:
   tail=json.loads(pc('j=v/'+repr(key)+r"""
f=j/'console.log'
if not f.exists():print('null')
else:
 with f.open('rb')as stream:
  stream.seek(max(0,f.stat().st_size-12000))
  line=next((s for s in reversed(stream.read().decode(errors='ignore').splitlines()) if s.startswith('E') and s.endswith('}') and '"step":' in s),None)
  print(json.dumps(line))
"""))
   if tail:
    e,m,seed,lr,raw=tail.split(' ',4)
    a=json.loads(raw);msg.append(f"- PC {key} {e} {m} 시드 {seed}, {a['step']} step. 로그 {a['at'][:19]} UTC.")
  except Exception:traceback.print_exc()
 for i in range(2,6):
  key='dyn%02d'%i;folder=V/'run'/key
  if not(folder/'accepted.json').exists() or (V/'out'/key/'verified_all.json').exists():continue
  plan=rd(folder/'plan.json');target=rd(folder/'accepted.json')['slug']
  f=root/(key+'.json');seen=rd(f)if f.exists()else {}
  data=subprocess.run(['timeout','18','kaggle','kernels','logs','-f',target],capture_output=True,text=True,errors='replace')
  for line in data.stdout.splitlines():
   m=re.search(r'(E\d\d) ([a-z_]+) ([0-9]+) ([^ ]+) (\{.*\})',line)
   if not m:continue
   ex,name,seed,lr,raw=m.groups()
   try:z=json.loads(raw)
   except Exception:continue
   for gpu,keys in plan['devices'].items():
    if ex+':'+name in keys and z['at']>seen.get(gpu,{}).get('at',''):
     seen[gpu]=dict(ex=ex,name=name,seed=int(seed),initial_lr=lr,**z)
  if seen:dump(f,seen)
  for gpu,a in sorted(seen.items()):
   kind='학습률 탐색 '+a['initial_lr'] if a['seed']==plan['pilot_seed'] else '본학습 시드 '+str(a['seed'])
   msg.append(f"- D{i:02d} {gpu} {a['ex']} {a['name']} {kind}, {a['step']} step, GPU 할당 최대 {a['gpu_MiB']:.0f} MiB. 마지막 로그 {a['at'][:19]} UTC.")
 pm=V/'out/p_matrix'
 stage=sorted(p for p in pm.glob('*/matrix.json') if not(p.parent/'paired.json').exists())
 if stage:
  a=stage[0].parent;state='행렬 저장 후 대기' if not(a/'solve/run.json').exists()else '방정식 풀이 단계'
  msg.append(f"- 자체 C-HiDeNN {a.name} p=2 {state}. 잔차와 변위 검산 전.")
 (V/'out/status00a.md').write_text('\n'.join(msg));print(now(),*msg,flush=True)
 return len(summaries)
if __name__=='__main__':
 if not(root/'run.json').exists():record(root,dict(assignment=sha(V/'conf/dynamic_assignment.csv'),period_s=180,read_only=True))
 while True:
  try:
   if show()==50:break
  except Exception:traceback.print_exc()
  time.sleep(180)
