if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from package import *
import collect,traceback,shutil
root=V/'out/local_chain'
mapping=[a for a in rows(V/'conf/dynamic_assignment.csv')if a['stage']=='local']
pairs=sorted(set(a['ex']+':'+a['model']for a in mapping),key=lambda q:(q[:3],0 if q.endswith('_s')else 1,q))
assert len(pairs)==20 and len(mapping)==60
master=rd(V/'conf/fit.json')
for k in pairs:
 assert sorted(int(a['seed'])for a in mapping if a['ex']+':'+a['model']==k and a['device']=='PC')==master['seeds']
assert not set(pairs)&{k for i in range(1,6) for a in rd(V/('run/dyn%02d/plan.json'%i))['devices'].values() for k in a}
stamp=V/'out/status13.md'
def say(s):
 print(now(),s,flush=True)
 stamp.write_text('### 로컬 PC 후속 배정\n- '+s)
room=r"""
import psutil
mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
other=any(p.name().lower().startswith(('engine_win64','starter_win64'))for p in psutil.process_iter())
free=psutil.virtual_memory().available/2**30
disk=shutil.disk_usage(v).free/2**30
ok=mem>3500 and free>2.0 and disk>26 and not other
"""
worker=room+r"""
import csv,zipfile
assert ok
w=v/job
assert not(w/'request.json').exists() and not(w/'res').exists()
assert sha(w/'code.zip')==cfg['payload']
with zipfile.ZipFile(w/'code.zip')as z:z.extractall(w/'code')
assert sha(w/'code/plan.json')==cfg['plan'] and sha(w/'code/index.csv')==cfg['split']
plan=get(w/'code/plan.json')
assert plan['devices']=={'PC':[pair]} and sha(w/'code/fit.py')==plan['fit_sha']
data=d/'data';ex=pair[:3]
if ex=='E09':data=v/'e09_combined'
n=restored=0
for row in csv.DictReader((w/'code/index.csv').open(encoding='utf-8-sig')):
 k=row['run_id']
 if k[:3]!=ex or row['split']not in ('train','val','test'):continue
 path=P(row['example'])/(k+'.zarr')
 source=d/'data'/path
 if k in cfg['restore']:
  source=v/'restored'/k/path
  assert sha(v/'restored'/k/(k+'.tar'))==cfg['restore'][k]
  restored+=1
 assert (source/'.verified').is_file(),k
 if ex=='E09':
  if not(data/path).exists():shutil.copytree(source,data/path)
  assert sha(source/'.verified')==sha(data/path/'.verified')
 n+=1
assert n==cfg['n'] and restored==len(cfg['restore'])
with (w/'request.json').open('x')as f:json.dump(dict(**cfg,free_GiB=free,gpu_MiB=mem,restored_count=restored),f)
with (w/'console.log').open('xb')as f:
 result=subprocess.run([sys.executable,'-Bu',str(w/'code/fit.py'),str(data),str(w/'res'),'PC'],cwd=w,env=dict(os.environ,OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1'),stdout=f,stderr=subprocess.STDOUT)
receipt=dict(code=result.returncode,at=time.time())
with (w/'exit.json').open('x')as f:json.dump(receipt,f)
print(json.dumps(receipt))
"""
def stage(i,k):
 ex=k[:3];key=f'local{i:02d}';x=V/'run'/key;out=V/'out'/key
 r=[a for a in rows(V/'conf/index.csv') if a['run_id'][:3]==ex and a['split']in ('train','val','test')]
 recovered={a['run_id']:rd(V/'out/recovery'/(a['run_id']+'.json'))['archive_sha'] for a in r if (V/'out/recovery'/(a['run_id']+'.json')).exists()}
 assert len(recovered)==(14 if ex=='E09'else 0)
 for a in r:
  if a['split']!='test':continue
  folder=V/'out/recovery/data' if a['run_id'] in recovered else COMP/'work/dynamic'
  assert (folder/a['example']/(a['run_id']+'.zarr')/'.verified').exists()
 if not x.exists():
  plan=dict(master,devices={'PC':[k]},cache_ram=(ex!='E10'),case_count=len(r),recovery=recovered)
  script=root/'local_fit.py'
  package(x,plan,script)
 plan=rd(x/'plan.json')
 assert plan['devices']=={'PC':[k]} and plan['recovery']==recovered and plan['fit_sha']==sha(root/'local_fit.py')
 cfg=dict(job=key,commit=plan['commit'],payload=sha(x/'code.zip'),split=plan['split_sha'],plan=sha(x/'plan.json'),n=len(r),restore=recovered)
 if not(out/'run.json').exists():record(out,cfg)
 assert rd(out/'run.json')['config']==cfg
 return key,x,out,cfg
def run(i,k):
 key,x,out,cfg=stage(i,k)
 collect.dest=out;collect.plan=rd(x/'plan.json')
 folder=k.replace(':','_')
 if (out/'pc'/folder/'verified.json').exists():return
 if not(out/'attempt.json').exists():
  while True:
   try:
    info=json.loads(pc(room+'\nprint(json.dumps([ok,free,mem,disk,other]))'))
   except (RuntimeError,subprocess.SubprocessError):say('PC 연결 확인 대기. 제출 전.');time.sleep(180);continue
   ok,ram,gpu,disk,other=info
   if ok and shutil.disk_usage(V).free>20*2**30:break
   say(f'{k} 대기. PC RAM {ram:.2f} GiB, VRAM {gpu} MiB, 디스크 {disk:.1f} GiB, 해석 중 {other}.');time.sleep(120)
  deliver(key,{'code.zip':x/'code.zip'})
  with (out/'attempt.json').open('x')as f:json.dump(dict(at=now(),cfg=cfg),f)
  say(f'{k} 3시드 PC 요청 전달 중. 결과 검산 전.')
  ans=json.loads(pc('cfg='+repr(cfg)+'\njob=cfg["job"]\npair='+repr(k)+'\n'+worker,86400))
  dump(out/'receipt.json',ans)
 else:
  ans=json.loads(pc('print((v/'+repr(key+'/exit.json')+').read_text())'))
 assert ans['code']==0
 say(f'{k} 종료, 결과 회수 중.')
 proof=collect.verify(collect.fetch_pc(folder,key))
 assert proof['seeds']==3
 with (V/'out/status14.md').open('a')as f:print(f"- PC {k} 3시드 회수·검산. 변형체 RMSE {proof['case_mm']:.4f} mm, 95% 구간 {proof['ci95'][0]:.4f}~{proof['ci95'][1]:.4f} mm.",file=f)
if __name__=='__main__':
 try:
  if not(root/'run.json').exists():record(root,dict(fit=sha(V/'src/fit.py'),devices=pairs,worker_sha=hashlib.sha256(worker.encode()).hexdigest(),assignment=sha(V/'conf/dynamic_assignment.csv')))
  code=(V/'src/fit.py').read_text()
  assert code.count('cache_ram=True')==2 and rd(root/'run.json')['config']['fit']==sha(V/'src/fit.py')
  code=code.replace('cache_ram=True',"cache_ram=c['cache_ram']")
  compile(code,'fit.py','exec')
  if not(root/'local_fit.py').exists():(root/'local_fit.py').write_text(code)
  assert (root/'local_fit.py').read_text()==code
  for i,k in enumerate(pairs,1):stage(i,k)
  say('20개 조합 × 3시드. E04 검산과 신규 충돌 14건의 결과 회수 후 메모리·디스크를 재확인하고 순차 실행.')
  while len(list((V/'out/dyn01/pc').glob('*/verified.json')))!=2 or len(list((V/'out/unseen').glob('E*/receipt.json')))!=14:
   time.sleep(120)
  for i,k in enumerate(pairs,1):run(i,k)
  say('후속 20조합 60회 검산 완료.')
 except Exception as exc:
  traceback.print_exc();say('PC 배정 보류. '+type(exc).__name__+' 확인 필요. 중복 요청 없음.');raise
