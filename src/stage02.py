if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from package import *
import collect,shutil,traceback
r=V/'run/dyn02';job=V/'out/dyn02';modeltest=V/'out/neuralcheck';msg=V/'out/status07.md'
plan=rd(modeltest/'run.json')['config']
grid=[x for xs in plan['devices'].values()for x in xs]
assert len(set(grid))==len(grid)==6
assert not set(grid)&{a for xs in rd(V/'run/dyn01/plan.json')['devices'].values()for a in xs}
def say(s):
 print(now(),s,flush=True)
 msg.write_text('### 후속 PhysicsNeMo 실험\n- E04·E08 Transolver, GeoTransolver, FIGConvUNet 6개 조합. '+s)
def ready():
 files=[modeltest/(a.replace(':','_')+'.json')for a in grid]
 count=sum(p.exists()for p in files)
 done=len(list((V/'out/dyn01/kaggle').rglob('verified.json')))
 if count<6:
  if subprocess.run(['tmux','has-session','-t','=cae-v2-ncheck'],stderr=-3).returncode!=0:raise RuntimeError('preflight failed')
 if count<6 or done!=2:
  say(f'학습 전 검사 {count}/6, E08 선행 결과 검산 {done}/2. 대기 중.');return False
 assert all(rd(f)['src']==sha(V/'src/fit.py')for f in files)
 s=subprocess.check_output(['kaggle','quota'],text=True,timeout=100)
 if float(next(x for x in s.splitlines()if x.strip().startswith('GPU ')).split()[2].removesuffix('h'))<12:
  say('GPU 잔량 부족으로 갱신 대기.');return False
 if shutil.disk_usage(V).free<15*2**30:say('로컬 결과 보관 공간 확인 대기.');return False
 return True
def run():
 if not (job/'run.json').exists():record(job,dict(plan=plan,kernel=sha(V/'src/physics_kernel.py'),push=sha(V/'src/push02.py')))
 if not (r/'attempt.json').exists():
  while not ready():time.sleep(120)
  if not r.exists():
   digest=package(r,plan);dump(r/'check.json',dict(code=digest,checks={f.name:sha(f)for f in modeltest.glob('E*.json')}))
  say('선행 결과와 학습 전 검사를 통과해 비공개 제출 전 계정·중복 확인 중.')
  subprocess.run([str(P.home()/'.local/share/pipx/venvs/kaggle/bin/python'),'-Bu',str(V/'src/push02.py')],check=True)
 target=rd(r/'accepted.json')['slug']
 while True:
  try:
   s=subprocess.check_output(['kaggle','kernels','status',target],text=True,timeout=100)
  except subprocess.SubprocessError:time.sleep(120);continue
  if 'COMPLETE' in s:break
  if any(a in s for a in ['ERROR','FAILED','CANCEL']):raise RuntimeError('worker stopped')
  say('1회 제출, 커널 상태 '+s.split('KernelWorkerStatus.')[-1].split('"')[0][:30]+'.')
  time.sleep(180)
 dest=job/'kaggle'
 if not list(dest.rglob('exit.json')):
  say('커널 종료, 비공개 예측·가중치 회수 중.')
  subprocess.run(['kaggle','kernels','output',target,'-p',str(dest)],check=True,timeout=3000)
 assert rd(next(dest.rglob('exit.json')))==[0,0]
 collect.plan=rd(r/'plan.json')
 done={}
 for p in dest.rglob('done.json'):
  done[p.parent.name]=collect.verify(p.parent)
 assert set(done)=={x.replace(':','_')for x in grid}
 dump(job/'verified_all.json',done);say('6개 조합 × 3시드 시험 예측 회수·교차 검산 완료.')
try:run()
except Exception as e:
 say('진행 보류. '+type(e).__name__+' 발생. 중복 제출 없이 로그 확인 필요.');raise

