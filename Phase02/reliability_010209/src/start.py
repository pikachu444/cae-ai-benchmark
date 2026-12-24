import pathlib,sys,os,json,base64,zlib,time
import numpy as np
here=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(here.parent/'pilot_010209/src'))
from pc import pc
os.chdir(here)
cmd=(here/'src/remote.py').read_text()
worker=(here/'src/worker.py').read_text()
def get(k,action='run',folder='cycle'):
 d=here/'oc'/k
 if action=="held":
  assert k=="D02B3" and not (d/"summary.json").exists() and pc(cmd+"\nprint((out/'cycle'/'D02B3').exists())")=="False"
  action="run"
 elif action=="run":
  if d.exists():raise RuntimeError('no duplicate '+k)
  d.mkdir()
  (d/'request.json').write_text(json.dumps(dict(time=time.time(),k=k,action=action,folder=folder)))
 t=pc(cmd+f"\nk={k!r};action={action!r};folder={folder!r}\n"+worker,wait=600)
 q=json.loads(t.splitlines()[-1]);s=q['summary']
 a=np.frombuffer(zlib.decompress(base64.b64decode(q['array'])),dtype='<f8').reshape(-1,len(s['keys']))
 assert a.shape[0]==s['count']
 (d/'summary.json').write_text(json.dumps(s,indent=1));np.save(d/'hist.npy',a)
 print(k,*[s[x]for x in ['cycles','count','peak','time','mom','contact','corr','frames','last']],flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  print('next',arg,flush=True)
  get(arg.lstrip('+'),'read' if arg.startswith('+')else'run')
