"""Serial, one attempt per private job. Never dispatch after an uncertain result."""
if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from package import *
import collect,shutil,tarfile,traceback,zarr,numpy as np
root=V/'out/sweep'
cfg=rd(V/'conf/sweep.json')
assign=rows(V/'conf/dynamic_assignment.csv')
idx=rows(V/'conf/index.csv')
def paths(n):
 key='dyn%02d'%n
 return V/'run'/key,V/'out'/key
def say(s):
 print(now(),s,flush=True)
 (V/'out/status11.md').write_text('### Kaggle 후속 배정 D03~D05\n- '+s)
def checkdata(e):
 target=root/'reference';archive=C/'data_v1/ds_v1'/(e+'.cbtar')
 assert sha(archive)==cfg['sha'][e]
 rr=[x for x in idx if x['run_id'].startswith(e)and x['split']in ('train','val','test')]
 needed={x['example']+'/'+x['run_id']+'.zarr'for x in rr}
 test={x['example']+'/'+x['run_id']+'.zarr'for x in rr if x['split']=='test'}
 assert len(needed)==len(rr) and test
 expected={2,3,4} if e=='E03' else {2}
 with tarfile.open(archive)as t:
  verified=set();meta=set()
  for m in t:
   assert m.name.startswith(e+'_') and (m.isfile()or m.isdir()) and '..'not in P(m.name).parts
   parts=P(m.name).parts
   if len(parts)<3:continue
   k='/'.join(parts[:2])
   if k not in needed:continue
   if len(parts)==3 and parts[2]=='.verified':verified.add(k)
   if len(parts)==3 and parts[2] in ('.zattrs','zarr.json'):
    a=json.loads(t.extractfile(m).read());attrs=a.get('attributes',a)
    assert {p['id']for p in attrs['parts']if p['rigid']}==expected,k
    meta.add(k)
   if k in test and not(target/m.name).exists():t.extract(m,target,filter='data')
 assert needed==verified==meta,(e,len(verified),len(meta),len(needed))
 for k in test:
  a=zarr.open_group(str(target/k),mode='r')
  part=a['mesh/node_part'][:];assert expected<set(part)
  assert np.isfinite(a['fields/displacement'][-1]).all()
 info=dict(sha=cfg['sha'][e],rigid=sorted(expected),cases=len(rr),test=len(test))
 dump(root/(e+'.json'),info)
 print(now(),e,info,flush=True)
def prepare(n):
 x,job=paths(n);examples=cfg['groups'][n-3]
 plan=rd(V/'conf/fit.json');assert sha(V/'conf/index.csv')==plan['split_sha']
 selected=[a for a in assign if a['stage']=='sweep' and a['ex'] in examples]
 assert all(a['device']=='Kaggle'and a['index_sha']==plan['split_sha']for a in selected)
 sets={e:sorted(set(a['ex']+':'+a['model'] for a in selected if a['ex']==e))for e in examples}
 lanes={'K0':sets[examples[0]],'K1':sets[examples[1]]}
 if n==3:
  lanes['K0'].append(lanes['K1'].pop(0))
 pairs=[q for a in lanes.values()for q in a]
 assert len(set(pairs))==len(pairs) and len(pairs) in (6,8)
 assert sorted((a['ex']+':'+a['model'],int(a['seed']))for a in selected)==sorted((q,i)for q in pairs for i in plan['seeds'])
 for j in range(1,n):
  assert not set(pairs)&{q for a in rd(paths(j)[0]/'plan.json')['devices'].values()for q in a}
 for e in examples:
  if not(root/(e+'.json')).exists():checkdata(e)
  assert rd(root/(e+'.json'))['sha']==cfg['sha'][e]
 plan.update(devices=lanes,archives={e:cfg['sha'][e]for e in examples})
 if not x.exists():
  digest=package(x,plan)
  dump(x/'check.json',dict(code=digest,plan=sha(x/'plan.json'),input=sha(V/'conf/sweep.json'),dispatcher=sha(V/'src/push_multi.py'),kernel=sha(V/'src/physics_kernel.py')))
 check=rd(x/'check.json');plan=rd(x/'plan.json')
 assert check==dict(code=sha(x/'code.zip'),plan=sha(x/'plan.json'),input=sha(V/'conf/sweep.json'),dispatcher=sha(V/'src/push_multi.py'),kernel=sha(V/'src/physics_kernel.py'))
 assert plan['devices']==lanes
 with zipfile.ZipFile(x/'code.zip') as z:
  assert z.testzip() is None and json.loads(z.read('plan.json'))==plan
  assert hashlib.sha256(z.read('fit.py')).hexdigest()==plan['fit_sha']
 if not(job/'run.json').exists():record(job,dict(batch=n,checks=check,devices=lanes))
 return pairs
def cli(*args):return subprocess.check_output(['kaggle',*args],timeout=120,text=True)
def dispatch(n):
 x,job=paths(n);prev,pjob=paths(n-1)
 while not (pjob/'verified_all.json').exists():
  if n==3 and '진행 보류' in (V/'out/status07.md').read_text():raise RuntimeError('D02 requires review')
  say('D03 24회, D04 18회, D05 18회 배정 및 자료 확인 완료. D02 회수·검산 대기 중.')
  time.sleep(180)
 pairs=prepare(n)
 assert set(rd(pjob/'verified_all.json'))=={q.replace(':','_')for a in rd(prev/'plan.json')['devices'].values()for q in a}
 if not(x/'attempt.json').exists():
  while True:
   try:
    q=float(next(line for line in cli('quota').splitlines() if line.strip().startswith('GPU ')).split()[2].removesuffix('h'))
   except subprocess.SubprocessError:time.sleep(300);continue
   if q>=cfg['quota_min_h']and shutil.disk_usage(V).free>cfg['free_min_gib']*2**30:break
   say(f'D{n:02d} 대기. Kaggle 잔량 {q:.2f} h, Oracle 여유 {shutil.disk_usage(V).free/2**30:.1f} GiB.');time.sleep(1200)
  subprocess.run([str(P.home()/'.local/share/pipx/venvs/kaggle/bin/python'),'-Bu',str(V/'src/push_multi.py'),x.name],check=True)
 target=rd(x/'accepted.json')['slug']
 while True:
  try:s=cli('kernels','status',target).strip()
  except subprocess.SubprocessError:time.sleep(180);continue
  if 'COMPLETE' in s:break
  if any(z in s for z in ['ERROR','CANCEL','FAIL']):raise RuntimeError(s)
  say(f'D{n:02d} {len(pairs)}조합 × 3시드 1회 제출. 커널 상태 '+s.split('KernelWorkerStatus.')[-1].strip('"')+'.')
  time.sleep(180)
 dest=job/'kaggle';say(f'D{n:02d} 종료. 예측·가중치 회수 및 검산 중.')
 if not list(dest.rglob('exit.json')):subprocess.run(['kaggle','kernels','output',target,'-p',str(dest)],check=True,timeout=3800)
 assert rd(next(dest.rglob('exit.json')))==[0,0]
 collect.plan=rd(x/'plan.json')
 done={p.parent.name:collect.verify(p.parent,root/'reference')for p in dest.rglob('done.json')}
 assert set(done)=={q.replace(':','_') for q in pairs}
 dump(job/'verified_all.json',done)
 labels=[]
 for i in range(3,n+1):
  labels.extend([f"- {k} 3시드 검산 완료. 변형체 케이스 평균 {q['case_mm']:.4f} mm, 95% 구간 {q['ci95'][0]:.4f}~{q['ci95'][1]:.4f} mm." for k,q in rd(paths(i)[1]/'verified_all.json').items()])
 (V/'out/status12.md').write_text('\n'.join(labels))
if __name__=='__main__':
 try:
  if not(root/'run.json').exists():record(root,dict(sha=sha(V/'conf/sweep.json'),table=sha(V/'conf/dynamic_assignment.csv'),run_count=60))
  say('D03~D05 후보 60회. 분할별 자료와 강체 부품 검사 중.')
  assert sum(len(prepare(i))for i in (3,4,5))==20
  for i in (3,4,5):dispatch(i)
  say('D03~D05 20개 조합 × 3시드 검산 완료.')
 except Exception as e:
  traceback.print_exc();say('후속 실행 보류. '+type(e).__name__+' 확인 필요. 자동 재제출 없음.');raise
