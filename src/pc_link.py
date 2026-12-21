from context import *
import ast,base64,subprocess,zlib
tree=ast.parse((C/'kaggle/state/round18/dispatch.py').read_text())
a={x.targets[0].id:x.value for x in tree.body if isinstance(x,ast.Assign)and isinstance(x.targets[0],ast.Name)}
cmd=ast.literal_eval(a['ssh'])+ast.literal_eval(a['pc'].right)
base=r"""
import sys,os,json,time,hashlib,zlib,base64,subprocess,shutil
from pathlib import Path as P
sys.dont_write_bytecode=True
d=P('C:/SourceCodes/crashtral-study');s=d/'sims'
v=P('C:/SourceCodes/CAE-AI-Benchmark/Phase01/v2')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):return json.loads(f.read_bytes())
"""
def pc(src,timeout=120):
 proc=subprocess.run(cmd,input=(base+'\n'+src).encode(),capture_output=True,timeout=timeout)
 if proc.returncode:raise RuntimeError(proc.stderr.decode('utf-8','replace')[-1700:])
 return proc.stdout.decode('utf-8','replace').strip()
def pull(dest,name,h):
 if not dest.exists():
  b=base64.b64decode(pc(f"print(base64.b64encode((v/{name!r}).read_bytes()).decode())",480))
  assert hashlib.sha256(b).hexdigest()==h
  with dest.open('xb')as f:f.write(b)
 assert sha(dest)==h
def deliver(where,paths):
 args={k:[sha(f),base64.b64encode(zlib.compress(f.read_bytes())).decode()] for k,f in paths.items()}
 return pc("base=v/"+repr(where)+"\nfiles="+repr(args)+r"""
for key,(h,blob) in files.items():
 x=base/key;assert x.resolve().is_relative_to(base.resolve())
 if not x.exists():
  x.parent.mkdir(parents=True,exist_ok=True)
  with x.open('xb') as f:f.write(zlib.decompress(base64.b64decode(blob)))
 assert sha(x)==h
print('checked',len(files))
""")

