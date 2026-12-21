"""Observe only. No DDS updates, training, submission, deletion or cancellation by guessed IDs."""
from context import *
import traceback,shutil
folder=V/'run/audit_hold'
slug=rd(V/'run/dyn02/accepted.json')['slug']
assert slug=='pikachu444/cae-p1v2-d02-physics'
def get(*args):
 return subprocess.check_output(['kaggle',*args],timeout=60,text=True)
def status():
 raw=get('kernels','status',slug);assert raw.startswith(slug+' ')
 state=raw.split('KernelWorkerStatus.')[-1].strip().strip('"')
 quota=next(a.split() for a in get('quota').splitlines()if a.strip().startswith('GPU '))
 at=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime('%F %H:%M KST')
 row=dict(status=state,at=at,slug=slug,remaining=quota[2],refresh=quota[4])
 with (folder/'D02.jsonl').open('a')as f:print(json.dumps(row),file=f)
 print(row,flush=True)
 if state=='COMPLETE':note='종료 확인. 기존 커널의 기록만 보존합니다. 조기 종료는 감사 전 참고값으로만 식별합니다.'
 elif 'CANCEL'in state or state in ('ERROR','FAILED'):note='작업 종료 확인. 후속 제출은 없습니다.'
 else:note='원격 중단 미확인. Kaggle Version 1 화면의 Cancel Run이 필요합니다. 기존 CLI 응답에 실행 ID가 없습니다.'
 (V/'out/status07.md').write_text(f"### 선행 D02 상태\\n- {at} {state}, GPU 잔여 {quota[2]}. {note}".replace('\\n','\n'))
 return state
def preserve():
 # Archive only if the old job actually completed. Never publish these as new metrics.
 job=V/'out/dyn02';dest=job/'kaggle';plan=rd(V/'run/dyn02/plan.json')
 if not list(dest.rglob('exit.json')):
  if shutil.disk_usage(V).free<20*2**30:raise OSError('archive disk')
  subprocess.run(['kaggle','kernels','output',slug,'-p',str(dest)],check=True,timeout=3000)
 import collect
 collect.plan=plan
 evidence=[]
 for f in sorted(dest.rglob('done.json')):
  result=collect.verify(f.parent)
  for a in sorted(f.parent.glob('seed*/fit.json')):
   z=rd(a);assert z['config']['plan']['cap']==4800
   evidence.append(dict(ex_model=f.parent.name,seed=z['config']['seed'],verified=sha(f.parent/'verified.json'),stop=z['stop'],steps=z['steps'],early_only=z['stop']=='early_stopping'and z['steps']<4800,released=False))
 assert len(evidence)==18
 table(folder/'d02_archived.csv',evidence)
 (V/'out/status38.md').write_text(f"- D02 보존한 기록 {len(evidence)}회, 이 중 상한 미만 조기 종료 {sum(a['early_only']for a in evidence)}회. 새 비교표 반영 0회.")
if __name__=='__main__':
 record(folder/'monitor',dict(slug=slug,preaudit=sha(folder/'protocol_v3_at_pause.json'),isolation=True,period_s=180))
 while True:
  try:s=status()
  except (subprocess.SubprocessError,StopIteration):traceback.print_exc();time.sleep(180);continue
  if s=='COMPLETE':preserve();break
  if s in ('ERROR','FAILED')or 'CANCEL'in s:break
  time.sleep(180)
