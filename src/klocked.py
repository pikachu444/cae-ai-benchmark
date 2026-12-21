"""Consume the one-shot ledger. Never push if a prior attempt has unknown state."""
if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from locked import *
import shutil,base64,traceback
groups=[(a,b,m) for a,b in [('E01','E05'),('E03','E07'),('E02','E06')]for m in ('transolver','geotransolver','figconvunet')]
ds='pikachu444/crashtral-data-v1'
state=V/'out/status18.md'
def say(s):print(now(),s,flush=True);state.write_text('### 새 선택 기준의 Kaggle 배정\n- '+s)
def cli(*args):return subprocess.check_output(['kaggle',*args],text=True,timeout=130).strip()
def renderer(tag,p):
 plan=rd(p/'run.json');archives=rd(V/'conf/sweep.json')['sha']
 assert plan['config']['code']==sha(p/'code.zip')
 checks=sorted({(e,archives[e]) for e,m in plan['config']['jobs'].values()})
 code=(V/'src/physics_kernel.py').read_text().replace('caev2d02','p1locked'+tag)
 code=code[:code.index('for e,digest in ')]+'for e,digest in '+repr(checks)+':\n'+code[code.index(" f,=P('/kaggle/input')"):]
 code=code.replace("str(r/'fit.py')","str(r/('K'+str(i))/'fit.py')").replace("env=dict(os.environ,","env=dict(os.environ,PYTHONPATH=str(r),")
 code=code.replace('INSERT_PAYLOAD',base64.b64encode((p/'code.zip').read_bytes()).decode()).replace('INSERT_SHA',sha(p/'code.zip'))
 compile(code,'runner.py','exec')
 assert "str(r/('K'+str(i))/'fit.py')"in code and 'PYTHONPATH=str(r)' in code
 return code
def remotecheck():
 src="""from kaggle import api
from kaggle.api.kaggle_api_extended import ApiGetDatasetRequest
q=ApiGetDatasetRequest();q.owner_slug,q.dataset_slug='pikachu444','crashtral-data-v1'
with api.build_kaggle_client()as client:
 d=client.datasets.dataset_api_client.get_dataset(q)
 assert d.is_private is True and d.current_version_number==17
"""
 subprocess.run([str(P.home()/'.local/share/pipx/venvs/kaggle/bin/python'),'-c',src],check=True,timeout=120)
 assert cli('datasets','status',ds).lower()=='ready'
def waitcheck(i,prev):
 while True:
  problem=''
  for proof in (V/'out/dyn02/verified_all.json',V/'out/l2_check/ok.json'):
   if not proof.exists():problem='D02 시험 회수·검산과 통일 코드 점검 대기'
  if not problem and not (V/'out/pilot_cases'/ (groups[i-1][2]+'_rate.json')).exists():problem='모델별 학습률 검산 대기'
  if not problem and i>=7:
   q=P(os.environ['B'])/'out/pc_01/live.json'
   if not q.exists() or sum(t['accepted']for t in rd(q)['receipts'].values())<64:problem='연구2 01·02 학습 설계 64건 QC 우선'
  if not problem:
   assert len(rd(V/'out/dyn02/verified_all.json'))==6 and rd(V/'out/l2_check/ok.json')['ok']
   try:
    result=cli('quota');hours=float(next(l for l in result.splitlines()if l.strip().startswith('GPU ')).split()[2].removesuffix('h'))
    need=max(sum(float(q['upper_h'])for q in ledger if q['ex']==e and q['model']==groups[i-1][2])for e in groups[i-1][:2])
    if hours<max(3.0,1.4*need+1):problem=f'쿼터 {hours:.2f} h, 다음 묶음 여유 부족으로 갱신 대기'
    elif shutil.disk_usage(V).free<20*2**30:problem='Oracle 디스크 대기'
    else:
     assert 'COMPLETE' in cli('kernels','status',prev)
     return hours
   except subprocess.SubprocessError:problem='제출 전 Kaggle 상태 확인 대기'
  say(f'L{i:02d} 미제출. '+problem+'. 선행 작업의 중복 제출은 하지 않습니다.');time.sleep(180)
def go():
 previous=rd(V/'run/dyn02/accepted.json')['slug']
 for i,(a,b,m)in enumerate(groups,1):
  tag=f'L{i:02d}';target='pikachu444/cae-p1-rel-'+tag.lower()
  p=plans/tag;job=r/tag;dest=job/'kaggle'
  if (job/'checked.json').exists():previous=target;continue
  jobs={'K0':[a,m],'K1':[b,m]}
  if not (p/'attempt.json').exists():
   hours=waitcheck(i,previous)
   for e in (a,b):assert rd(V/'out/sweep'/(e+'.json'))['sha']==rd(V/'conf/sweep.json')['sha'][e]
   if not p.exists():bundle(p,jobs)
   assert rd(p/'run.json')['config']['jobs']==jobs
   meta=rd(C/'kaggle/build/crashtral-spec-r18/kernel-metadata.json');meta.update(id=target,title=target.split('/')[1],kernel_sources=[])
   assert meta['is_private'] is True and meta['dataset_sources']==[ds] and not meta['competition_sources']
   remotecheck()
   listing=cli('kernels','list','--mine','--page-size','100','--csv')
   assert listing.startswith('ref,')and target not in listing
   for slug in ['crashtral-spec-r18','cae-static-e8e9-s01']:assert 'COMPLETE' in cli('kernels','status','pikachu444/'+slug)
   kernel=p/'kernel';kernel.mkdir(exist_ok=False)
   dump(kernel/'kernel-metadata.json',meta);(kernel/'runner.py').write_text(renderer(tag,p))
   record(job,dict(slug=target,private=True,quota=hours,dataset=ds,version=17,plan=sha(p/'run.json'),runner=sha(kernel/'runner.py')))
   with (p/'attempt.json').open('x')as f:json.dump(dict(slug=target,at=now()),f)
   ans=cli('kernels','push','-p',str(kernel));assert 'successfully pushed'in ans and target in ans
   dump(p/'accepted.json',dict(slug=target,message=ans,at=now()))
  assert rd(p/'accepted.json')['slug']==target
  while True:
   try:s=cli('kernels','status',target)
   except subprocess.SubprocessError:time.sleep(180);continue
   if 'COMPLETE'in s:break
   assert not any(k in s for k in ('ERROR','FAILED','CANCEL')),s
   say(f'{tag} {a}·{b} {m} 1회 접수. 상태 '+s.split('KernelWorkerStatus.')[-1].strip('"')+'.');time.sleep(180)
  say(f'{tag} {m} 종료. 회수·시험 검산 중.')
  if not list(dest.rglob('exit.json')):subprocess.run(['kaggle','kernels','output',target,'-p',str(dest)],timeout=3000,check=True)
  assert rd(next(dest.rglob('exit.json')))==[0,0]
  results={}
  for lane,(ex,method)in jobs.items():
   f,=dest.rglob(ex+'_'+method+'/done.json')
   assert sha(p/lane/'plan.json')==rd(p/'run.json')['config']['configs'][lane]
   results[ex]=verify(f.parent,rd(p/lane/'plan.json'),tag)
  dump(job/'checked.json',results);previous=target
  with (V/'out/status19.md').open('a')as f:
   for ex,z in results.items():
    score=z['rel_pct'];print(f"- {tag} {ex} {m} {z['seed_count']}시드. 상대 L2 {score['v']:.3f}% [{score['lo']:.3f}–{score['hi']:.3f}]. 상한 {z['cap']}/{z['seed_count']}.",file=f)
 say('L01~L09 검산 완료. 다음 묶음은 배정표의 별도 단계입니다.')
if __name__=='__main__':
 try:
  args=dict(ledger=sha(V/'conf/primary.csv'),groups=groups,validator=sha(V/'src/locked.py'),train=sha(V/'src/fit_l2.py'),metric=sha(V/'src/l2_core.py'),count=sum(2*len(seeds(a))for a,b,m in groups))
  assert args['count']==30
  if not(r/'run.json').exists():record(r,args)
  assert rd(r/'run.json')['config']['train']==args['train']
  go()
 except Exception as e:
  traceback.print_exc();say('자동 제출 보류. '+type(e).__name__+' 발생. logs/klocked.log를 확인하며 자동 재제출하지 않습니다.');raise
