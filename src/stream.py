from context import *
import re
d=V/'run/dyn01';target=rd(d/'accepted.json')['slug']
if not (d/'stream/run.json').exists():record(d/'stream',dict(target=target,interval=150,mode='read only'))
seen={}
while True:
 p=subprocess.run(['timeout','18','kaggle','kernels','logs','-f',target],capture_output=True,text=True)
 for line in p.stdout.splitlines():
  m=re.search(r'E08 (crashtral_[sm]) ([0-9]+) ([^ ]+) (\{.*\})',line)
  if not m:continue
  model,seed,lr,raw=m.groups()
  try:info=json.loads(raw)
  except Exception:continue
  if seed=='412':continue
  if model in seen and seen[model]['at']>=info['at']:continue
  seen[model]=dict(**info,seed=seed,rate=lr)
 if seen:
  dump(d/'stream/info.json',seen)
  msg=[]
  for name,v in sorted(seen.items()):
   msg.append(f"- E08 {name} 시드 {v['seed']} {v['step']} step, GPU 할당 최대 {v['gpu_MiB']:.0f} MiB. 로그 시각 {v['at'][:19]} UTC.")
  print(now(),*msg,flush=True);(V/'out/status02b.md').write_text('### Kaggle에서 직접 확인한 학습 기록\n'+'\n'.join(msg))
 s=subprocess.run(['kaggle','kernels','status',target],capture_output=True,text=True,timeout=80).stdout
 if any(t in s for t in ['COMPLETE','CANCEL','ERROR','FAILED']):break
 time.sleep(150)
