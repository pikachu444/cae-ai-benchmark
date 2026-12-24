from audit_archive import *
from model_map import make
from check_remote import write_sums
def seal(n):
 tmp=D/n
 dst=L/n
 if dst.is_file():return
 with zipfile.ZipFile(tmp) as z:
  ns=z.namelist()
  assert len(ns)==len(set(ns))
  if n.startswith('05_PC'):
   rows=[v for v in read(R/'dynamic_verified.csv') if v['capture']=='PC']
   assert len(rows)==11
   for v in rows:
    base='crashtral-study/'+v['source'].replace(chr(92),'/')+'/'
    for k in ['model','run','test']:
     with z.open(base+('model.pt' if k=='model' else k+'.json')) as f: assert hashlib.file_digest(f,'sha256').hexdigest()==v[k+'_sha256'],v['source']+k
  else:
   assert len([x for x in ns if x.endswith('.tar')])==10
   assert hashlib.sha256(z.read('crashtral/data_v1/raw/index.csv')).hexdigest()==read(R/'dynamic_verified.csv')[0]['index_sha256']
   assert all(P(x).stat().st_size==z.getinfo(x).file_size for x in ns)
  assert z.testzip() is None
 print(n,'verified')
 assert not dst.exists()
 tmp.rename(dst)
seal('05_PC_models.zip')
seal('04_Dynamic_data.zip')
it=jobs()
next(it)
next(it)
make()
write_sums()
print('local complete')
