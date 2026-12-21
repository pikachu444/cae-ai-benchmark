import base64,zipfile,io,subprocess as sp,sys,os,hashlib,tarfile,shutil,json
from pathlib import Path as P
r=P('/kaggle/temp/caev2d02');r.mkdir(parents=True)
out=P('/kaggle/working/runs')
if shutil.disk_usage(out.parent).free<6*2**30:raise RuntimeError("disk")
payload=base64.b64decode('INSERT_PAYLOAD')
assert hashlib.sha256(payload).hexdigest()=='INSERT_SHA'
with zipfile.ZipFile(io.BytesIO(payload)) as z:z.extractall(r)
for e,digest in [('E04','a888e4326018041be8e1ea43f17d3b6cb1a40d29c4f913ddde8438dfb39706da'),('E08','85d30a309301f9f59446e6211690bc93108c42307dfa238d9878c145c77fe60a')]:
 f,=P('/kaggle/input').rglob(e+'.cbtar')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
 with tarfile.open(f)as tf:
  for m in tf:
   assert (m.isfile()or m.isdir()) and '..' not in P(m.name).parts and m.name.startswith(e+'_')
   tf.extract(m,r/'data',filter='data')
print('Data verified',flush=True)
pins=r/'constraints.txt'
pins.write_text('torch==2.14.1\ntorchvision==0.29.1\nnumpy==2.2.6\n')
sp.run([sys.executable,'-m','pip','install','-q','torch==2.14.1','torchvision==0.29.1','--index-url','https://download.pytorch.org/whl/cu130'],check=True)
sp.run([sys.executable,'-m','pip','install','-q','-c',str(pins),'numpy==2.2.6','zarr>=3.1,<4','numcodecs','nvidia-physicsnemo==2.3.0','torch-geometric','omegaconf>=2.3'],check=True)
import torch
assert torch.cuda.device_count()>=2
out.mkdir()
jobs=[]
for i in [0,1]:
 print(i,torch.cuda.get_device_name(i),flush=True)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=str(i))
 jobs.append(sp.Popen([sys.executable,'-Bu',str(r/'fit.py'),str(r/'data'),str(out),'K'+str(i)],env=env,cwd=r))
ret=[p.wait()for p in jobs]
(out/'exit.json').write_text(json.dumps(ret))
assert not any(ret),ret

