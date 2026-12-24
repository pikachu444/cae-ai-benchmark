from start import *
from peaks import sha,P
def deliver(files):
 package={k:(sha(p),base64.b64encode(zlib.compress(p.read_bytes())).decode()) for k,p in files.items()}
 body=cmd+f"\npackage={package!r}\n"+r"""
base=out/'training'
for name,(h,b)in package.items():
 p=base/name
 assert p.resolve().is_relative_to(base.resolve())
 z=zlib.decompress(base64.b64decode(b));assert hashlib.sha256(z).hexdigest()==h
 if not p.exists():
  p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb')as f:f.write(z)
 assert sha(p)==h,name
print('Matched',len(package))
"""
 print(pc(body,wait=90))
 print(time.ctime(),len(files))
 return {k:sha(p)for k,p in files.items()}
def original():
 source=(here/'../../../crashtral/crashbench/src/crashbench').resolve()
 paths=['__init__.py','data/__init__.py','data/normalization.py','data/dataset.py','data/schema.py','models/__init__.py','models/baselines/__init__.py','models/baselines/surrogates.py']
 paths+=[str(f.relative_to(source))for f in (source/'models/crashtral_lite').glob('*.py')]
 files={'src/crashbench/'+k:source/k for k in paths}
 files.update({'dyn/manifest.csv':here/'dyn/manifest.csv','src/metrics.py':here/'src/metrics.py'})
 return files
if __name__=='__main__':
 hashes=deliver(original())
 (here/'report/model_source.json').write_text(json.dumps(hashes,indent=1))

