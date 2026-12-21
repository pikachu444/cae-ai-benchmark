from pc_link import *
import traceback,tarfile
root=V/'out/unseen'
worker=r"""
import psutil,tarfile,numpy as np
sys.path[:0]=[str(d),str(s)]
from sims import pilot,qc,history,to_zarr
p=v/'unseen'/k;deck=p/(k+'.k');meta=get(p/(k+'.json'));ex=P('C:/SourceCodes/.tools/opencourant-20261011/win64/OpenCourant/exec')
for name,h in config['fe'].items():assert sha((ex if name.endswith('.exe')else s)/name)==h
assert sha(deck)==a['deck'] and sha(p/(k+'.json'))==a['json']
if not(p/'request.json').exists():
 assert psutil.virtual_memory().available>1.35*2**30 and shutil.disk_usage(v).free>22*2**30
 assert not [q for q in psutil.process_iter() if q.name().lower().startswith(('engine_win64','starter_win64'))]
 request=dict(oracle=stamp,case=a,version=config['fe'],threads=2,git=subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD']).decode().strip())
 with (p/'request.json').open('x')as f:json.dump(request,f)
 j=pilot.launch(deck,threads=2)
 (p/'finish.json').write_text(json.dumps(j))
else:assert (p/'finish.json').exists(),'inspect existing run'
if not (p/'receipt.json').exists():
 timing=get(p/'finish.json')
 assert not('blocked' in timing or 'error' in timing),timing
 hist=history.export_history(deck,meta)
 q=qc.evaluate(p,meta)
 ok=q['passed']and all(q.get(x)!=None and 0<=q[x]<v0 for x,v0 in config['limits'].items())
 pack=dict(qc=q,history=hist,timing=timing,accepted=ok,request=get(p/'request.json'))
 if ok:
  store=p/(k+'.zarr')
  to_zarr.convert(p,store,split='test',tags='unseen_v2',qc=q)
  pack['verification']=to_zarr.verify(p,store)
  with tarfile.open(p/'reference.tar','x')as tf:
   for f in [store,p/'history.csv',p/'timing.json']:tf.add(f,arcname=f.name)
  pack['sha']=sha(p/'reference.tar')
 (p/'receipt.json').write_text(json.dumps(pack))
print((p/'receipt.json').read_text())
"""
if __name__=='__main__':
 lock=rd(root/'lock.json')
 def status():
  receipts=list(root.glob('E*/receipt.json'));valid=sum(rd(f)['accepted']for f in receipts)
  (V/'out/status03.md').write_text(f"### 동적 미공개 시험\n- 설계와 자체 C-HiDeNN 단일 라이브러리 고정. OpenCourant 결과 회수 {len(receipts)}/14, QC 통과 {valid}. 신경망 선정을 위해 사용하지 않음.")
 status()
 for a in lock['designs']:
  k=a['id'];p=root/k
  if (p/'receipt.json').exists():continue
  cfg=dict(lock=sha(root/'lock.json'),case=a,threads=2)
  if not(p/'run.json').exists():record(p,cfg)
  print(now(),'prepare',k,flush=True)
  files={k+t:p/(k+t)for t in ['.json','.k']}
  assert sha(files[k+'.k'])==a['deck']
  while True:
   room=json.loads(pc('''import psutil
print(json.dumps([psutil.virtual_memory().available/2**30,shutil.disk_usage(v).free/2**30,any(q.name().lower().startswith(('engine_win64','starter_win64'))for q in psutil.process_iter())]))'''))
   if room[0]>1.55 and room[1]>22 and not room[2]:break
   (V/'out/status03b.md').write_text(f"- PC 해석 시작 대기 {k}. 가용 메모리 {room[0]:.2f} GiB, 여유 디스크 {room[1]:.1f} GiB, 다른 솔버 사용 {room[2]}.")
   print(now(),'waiting',k,room,flush=True);time.sleep(90)
  deliver('unseen/'+k,files)
  (V/'out/status03b.md').write_text(f"- PC 해석 배정 {k}. 결과 파일을 받은 뒤 완료로 셉니다.")
  if not(p/'queue_v2/run.json').exists():record(p/'queue_v2',dict(cfg,ram=1.55))
  try:
   q=json.loads(pc('stamp='+repr(rd(p/'queue_v2/run.json'))+'\na='+repr(a)+'\nk=a["id"]\nconfig='+repr(lock['settings'])+'\n'+worker,14400).splitlines()[-1])
   if q['accepted']:
    fname=p/'reference.tar';pull(fname,'unseen/'+k+'/reference.tar',q['sha'])
    with tarfile.open(fname)as tar:tar.extractall(p/'reference',filter='data')
   dump(p/'receipt.json',q);print(now(),k,q['accepted'],flush=True);status()
  except Exception:
   traceback.print_exc();break

