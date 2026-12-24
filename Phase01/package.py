import csv,zipfile,hashlib,collections,os,sys,re,json,subprocess
from pathlib import Path as P
root=P.home()/'projects'
os.chdir(root)
D=root/'CAE-AI-Benchmark/Phase01'
C=P('crashtral');H=P('hidenn-study');W=H/'work';T=C/'comparison';R=T/'reports'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def j(p):return json.loads(p.read_bytes())
ship='1g84W1HqjxVW_Y-vGwR5jhtAjBMkHM1ok'
def hashf(p,alg='sha256'):
 with p.open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()
def upload(p):
 print('upload',p.name,p.stat().st_size,flush=True)
 subprocess.run(['rclone','copyto',str(p),'gdrive:'+p.name,'--drive-root-folder-id',ship,'--checksum','--immutable','--drive-chunk-size','64M','--retries','4','--low-level-retries','8','--stats','40s','--stats-one-line','--stats-log-level','NOTICE','--log-level','NOTICE'],check=True)
 print('uploaded',p.name,flush=True)
def pack(name,files,expected={},compress=False):
 dst=D/'files'/name
 src=sorted(set(p for p in files if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and '.ruff_cache' not in p.parts and '.git' not in p.parts and p.suffix not in ['.pyc','.pyo']))
 assert src
 if not dst.exists():
  tmp=D/name
  with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED,compresslevel=2 if compress else None,allowZip64=True) as z:
   for p in src:
    assert not p.is_absolute() and '..' not in p.parts
    if p in expected:assert hashf(p)==expected[p],p
    z.write(p)
  with zipfile.ZipFile(tmp) as z:
   assert len(z.namelist())==len(src) and z.testzip() is None
  tmp.rename(dst)
 print(name,len(src),'ready',flush=True)
 return dst
def files(folder):
 return list(folder.rglob('*'))
def jobs():
 rows=read(R/'dynamic_verified.csv')
 assert len(rows)==60
 for tag in ['R18','R16','R17','R15']:
  rr=[v for v in rows if v['capture']==tag]
  assert len(rr)=={'R18':14,'R16':16,'R17':15,'R15':4}[tag]
  fs=[];expected={}
  for v in rr:
   p=C/v['source']
   for n in ['model.pt','best.pt','last.pt','metrics.jsonl','test.json','run.json','val.json']:
    assert (p/n).is_file()
    fs.append(p/n)
   for k in ['model','run','test']:expected[p/('model.pt' if k=='model' else k+'.json')]=v[k+'_sha256']
  fs.append(C/'results'/('crashtral-spec-'+tag.lower())/'session_summary.json')
  yield pack('05_Dynamic_'+tag+'.zip',fs,expected)
 st=T/'kaggle_static01'
 sr=read(R/'independent_static.csv')
 fs=[];expected={}
 assert len(sr)==12
 for v in sr:
  p=st/'received/runs'/(v['model']+'_specialist_'+v['example'])
  for n in ['model.pt','best.pt','last.pt','metrics.jsonl','test.json','run.json','val.json','predictions.npz']:
   assert (p/n).is_file()
   fs.append(p/n)
  expected[p/'model.pt']=v['model_sha256']
  expected[p/'predictions.npz']=j(R/'static_evidence.json')['examples'][v['example']]['models'][v['model']]['predictions.npz']
 yield pack('05_Static_S01.zip',fs,expected)
 fs=[p for p in (C/'data_v1/raw').iterdir() if p.is_file() and (p.name.startswith('DONE') or p.suffix in ['.tar','.csv','.json'])]
 assert len([f for f in fs if f.suffix=='.tar'])==10
 yield pack('04_Dynamic_data.zip',fs,{C/'data_v1/raw/index.csv':rows[0]['index_sha256']})
if __name__=='__main__':
 for path in jobs():upload(path)
