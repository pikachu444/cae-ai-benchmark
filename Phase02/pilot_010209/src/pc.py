import ast,subprocess,pathlib,base64,zlib,sys,json,os,hashlib
from pathlib import Path as P
base=P(__file__).resolve().parents[1];os.chdir(base)
src=P.home()/'projects/crashtral/kaggle/state/round18/dispatch.py'
tree=ast.parse(src.read_text())
a={x.targets[0].id:x.value for x in tree.body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name)}
cmd=ast.literal_eval(a['ssh'])+ast.literal_eval(a['pc'].right)
def pc(script,wait=100):
 r=subprocess.run(cmd,input=script.encode('utf8'),capture_output=True,timeout=wait)
 if r.returncode: raise RuntimeError(str(r.stderr[-1200:]))
 return r.stdout.decode('utf8','replace').strip()
if __name__=='__main__':
 for f in ['generators/common.py','generators/front.py','generators/E07_bumper_crashbox.py','generators/E06_double_hat_rail_welded.py','generators/materials.py','generators/contact.py','run_opencourant.ps1','history.py','to_zarr.py','qc.py']:
  p=base/'ref'/P(f).name
  if not p.exists():p.write_bytes(zlib.decompress(base64.b64decode(pc("from pathlib import Path;import zlib,base64;print(base64.b64encode(zlib.compress(Path('sims/"+f+"').read_bytes())).decode())"))))
