"""One Drive manifest for E01/E02 intervention. Read only until the P2 FE gate is satisfied."""
if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from locked import *
from pc_link import pc
import traceback,shutil
Q=plans/'AR01';B=P(os.environ['B'])
archive=Q/'P1_AR01.zip';letter=Q/'HANDOFF_laptop_P1_AR01.md';master=Q/'manifest.json';handoff='gdrive:crashtral-study/'
target=V/'out/status20.md'
def say(s):
 target.write_text('### MGN-AR 안정화 시험\n- '+s);print(now(),s,flush=True)
def stage():
 Q.mkdir(exist_ok=False,parents=True)
 x={}
 with zipfile.ZipFile(archive,'x',compression=8)as z:
  for e in ('E01','E02'):
   p=Q/e;c=bundle(p,{'PC':[e,ar]})['PC']
   x[e]=dict(sha=sha(p/'code.zip'),plan=sha(p/'PC/plan.json'),commit=c['commit'],seeds=c['seeds'],lr=c['locked_lr'])
   z.write(p/'code.zip',e+'.zip')
  dump(master,dict(jobs=x,protocol=sha(V/'conf/protocol_v3.json'),split=sha(V/'conf/index.csv'),device='PC',after='P2_GEO01'))
  z.write(master,'manifest.json')
 letter.write_text(f"""# 노트북 조건부 인계 P1_AR01

연구2 P2_GEO01의 64개 해석과 이력 QC가 모두 끝나기 전에는 실행하지 않습니다. 수동 실행과 중복 제출은 금지합니다. 기존 PC 연결을 통해 아래 조건을 검사하고 Drive의 정확한 파일을 읽는 절차로만 접수합니다.

- 전용 입력 P1_AR01.zip. SHA-256은 {sha(archive)}입니다. 분할은 {sha(V/'conf/index.csv')}입니다. 커밋은 {commit()}입니다.
- 연구1의 E01 시드 41, E02 시드 41·73·103에 동일한 설정을 한 번씩 씁니다. MGN-AR만 해당합니다. 2 ms, 잡음 표준편차 0.01과 pushforward를 사용하며 학습률은 0.0002입니다. 추가 튜닝은 하지 않습니다. 검증은 변형체 상대 L2입니다. 연속 예측과 한 스텝은 분리합니다.
- v2 통일 코드 검산 통과, 기존 학습 종료, OpenCourant 비실행, GPU 여유 3.5 GiB 이상, RAM 2 GiB 이상과 디스크 26 GiB 이상을 확인합니다. 전원과 네트워크 연결을 유지합니다.
- 결과는 C:/SourceCodes/CAE-AI-Benchmark/Phase01/v2/P1_AR01_E01 및 P1_AR01_E02 아래에만 보관합니다. 조합별 request.json은 접수 증거입니다. 이전 작업이 확인되지 않거나 오류가 있으면 다음 예제로 넘어가지 않습니다.
""")
 record(Q,dict(packet=sha(archive),manual=sha(letter),manifest=sha(master),seeds=x,after='P2_GEO01',controller=sha(P(__file__))))
def upload():
 for f in (archive,letter):
  subprocess.run(['rclone','copyto',str(f),handoff+f.name,'--immutable'],timeout=160,check=True)
  assert hashlib.sha256(subprocess.check_output(['rclone','cat',handoff+f.name],timeout=120)).hexdigest()==sha(f)
before=r"""
import psutil,zipfile
drive,=P('G:/').glob('*/crashtral-study')
bundle=drive/'P1_AR01.zip';letter=drive/'HANDOFF_laptop_P1_AR01.md'
ram=psutil.virtual_memory().available/2**30;disk=shutil.disk_usage(v).free/2**30
gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
busy=any(p.name().lower().startswith(('engine_win64','starter_win64'))for p in psutil.process_iter())
idle=not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"]).strip()
ready=idle and ram>=2 and disk>26 and gpu>=3584 and not busy and bundle.exists() and letter.exists()
"""
worker=before+r"""
assert ready and sha(bundle)==lock['packet'] and sha(letter)==lock['manual']
g=v.parents[1]/'Phase02/geometry_v2/P2_GEO01'
assert get(g/'live.json')['stage']=='train_FE_complete'
proof=list((g/'runs').glob('*/receipt.json'));assert len(proof)==64 and all(get(p)['accepted'] for p in proof)
w=v/key;w.mkdir(exist_ok=False)
with zipfile.ZipFile(bundle)as z:
 assert hashlib.sha256(z.read('manifest.json')).hexdigest()==lock['manifest']
 assert set(z.namelist())=={'manifest.json','E01.zip','E02.zip'}
 data=z.read(e+'.zip');assert hashlib.sha256(data).hexdigest()==lock['seeds'][e]['sha']
 (w/'code.zip').write_bytes(data)
with zipfile.ZipFile(w/'code.zip')as z:
 assert all(not P(y).is_absolute()and '..'not in P(y).parts for y in z.namelist())
 z.extractall(w/'code')
folder=w/'code/PC';assert sha(folder/'plan.json')==lock['seeds'][e]['plan']
with (w/'request.json').open('x')as f:json.dump(dict(lock=lock,at=time.time(),e=e),f)
env=dict(os.environ,OMP_NUM_THREADS='1',PYTHONPATH=str(w/'code'),PYTHONNOUSERSITE='1')
with (w/'console.log').open('xb')as f:
 a=subprocess.run([sys.executable,'-Bu',str(folder/'fit.py'),str(d/'data'),str(w/'res'),'PC'],env=env,cwd=w,stdout=f,stderr=subprocess.STDOUT)
receipt=dict(exit=a.returncode,at=time.time(),key=key)
with (w/'exit.json').open('x')as f:json.dump(receipt,f)
print(json.dumps(receipt))
"""
def go():
 lock=rd(Q/'run.json')['config'];assert lock['controller']==sha(P(__file__))
 assert sha(master)==lock['manifest']and sha(archive)==lock['packet']and sha(letter)==lock['manual']
 q=B/'out/pc_01/live.json';checked=V/'out/l2_check/ok.json'
 while True:
  p=rd(q);n=sum(v['accepted']for v in p['receipts'].values())
  if n==64 and p['live']['stage']=='train_FE_complete' and len(list((B/'out/pc_01').glob('G*/verified.json')))==64 and checked.exists()and rd(checked)['ok']:break
  say(f'선행 연구2 QC {n}/64. 공통 코드 검산과 64건 회수 후에만 Drive에서 정한 E01·E02 한 조건을 실행합니다. 본학습 시작 전입니다.');time.sleep(180)
 import collect
 for e in ('E01','E02'):
  key='P1_AR01_'+e;dest=r/key
  if (dest/'verified.json').exists():continue
  if not(dest/'run.json').exists():
   while True:
    try:ok=json.loads(pc(before+'\nprint(json.dumps([ready,ram,gpu,disk,busy]))'))
    except (RuntimeError,subprocess.SubprocessError):time.sleep(120);continue
    if ok[0] and shutil.disk_usage(V).free>20*2**30:break
    say(f'{e} 시작 대기. PC RAM {ok[1]:.2f} GiB, GPU {ok[2]} MiB, 디스크 {ok[3]:.1f} GiB.');time.sleep(180)
   record(dest,dict(job=key,lock=lock,request=now()))
   say(f'{e} Drive 인계 접수 요청. 결과 회수 전.')
   ans=json.loads(pc('lock='+repr(lock)+'\ne='+repr(e)+'\nkey='+repr(key)+'\n'+worker,172800))
   dump(dest/'receipt.json',ans)
  assert rd(dest/'receipt.json')['exit']==0
  say(f'{e} 학습 종료. 원본 FE와 비교 검산 중.')
  collect.dest=dest
  d=collect.fetch_pc(e+'_meshgraphnet_ar',key)
  z=verify(d,rd(Q/e/'PC/plan.json'),key);dump(dest/'verified.json',z)
  with (V/'out/status21.md').open('a')as f:print(f"- {e} 잡음·pushforward 1조건 2 ms 검산 완료. 변형체 상대 L2 {z['rel_pct']['v']:.4f}%. 다음 튜닝 없음.",file=f)
 say('E01·E02 회수·검산 완료. 추가 튜닝 없이 종료합니다.')
if __name__=='__main__':
 try:
  compile(worker,'pc.ar','exec')
  if not Q.exists():stage()
  upload();go()
 except Exception as exc:
  traceback.print_exc();say('PC 대기열 검토 필요. '+type(exc).__name__+' 확인. 중복 전송 없음.');raise
