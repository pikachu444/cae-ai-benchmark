from pathlib import Path as P
import hashlib,os,datetime,json,zipfile,collections,csv,zlib,time
def stat(p):
 s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_blocks]
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
H=P.home(); J=H/'projects'; C=J/'crashtral'; A=P.cwd().parent; F=A/'files'
assert A==J/'CAE-AI-Benchmark/Phase01'
D={n:(size,h,id) for n,size,h,id in json.load(open("drive_01.json"))}
old={i['name']:i for i in map(json.loads,(A/'hashes.jsonl').read_text().splitlines())}
cutoff=datetime.datetime.fromisoformat('2026-12-19T08:51:00+00:00').timestamp()
assert len(D)==len(old)==17
receipts={}; removed=[];keep={}
def add(p,group,h,source):
 assert p.resolve()==p and p.is_file() and p.stat().st_nlink==1 and p.stat().st_uid==os.geteuid()
 removed.append(dict(path=str(p),stat=stat(p),sha256=h,group=group,backup=source))
for n,(size,h,id) in D.items():
 p=F/n if (F/n).exists() else C/'comparison/reports'/n
 assert (size,h)==(p.stat().st_size,old[n]['sha256']) and old[n]['stat']==[size,p.stat().st_mtime_ns]
 if p.stat().st_ctime>=cutoff or p.suffix!='.zip':assert digest(p)==h,n
 if p.suffix=='.zip':add(p,'upload_zip',h,id)
 else:keep[str(p)]=stat(p)
assert len(removed)==11
print('17 backup metadata hashes and unchanged local stamps OK',flush=True)
R14={v['Path']:v for v in json.load(open('drive_R14.json'))}
M=json.loads((C/'kaggle/state/recovery15/r14-manifest.json').read_text())
assert len(M)==len(R14)==318 and all((R14[k]['Hashes']['sha256'],R14[k]['Size'])==(v['sha256'],v['size']) for k,v in M.items())
rows=list(csv.DictReader((F/'01_Model_index.csv').open(encoding='utf-8-sig')))
assert len(rows)==len(set(r['model_path'] for r in rows))==72
Z={p.name:zipfile.ZipFile(p) for p in F.glob('05_*.zip')}
selected={J/r['model_path']:r for r in rows}
for p,r in selected.items():
 assert p.name=='model.pt' and r['model_path'] in Z[r['archive']].namelist()
 if r['capture']=='PC':
  p=C/'comparison/work/laptop'/p.parent.name/'model.pt'
  assert p.is_file(),p
 assert p.is_file() and p.resolve()==p,p
 keep[str(p)]=stat(p)
print('72 selected paths verified',flush=True)
def chk(p,h,zi=None):
 b=stat(p);s=hashlib.sha256();crc=0
 with p.open('rb') as f:
  while x:=f.read(2**20):
   s.update(x)
   if zi:crc=zlib.crc32(x,crc)
 assert s.hexdigest()==h and b==stat(p),p
 if zi:assert (zi.file_size,zi.CRC)==(b[2],crc),p
for tag in ['R15','R16','R17','S01','R18']:
 if tag=='S01':
  root=C/'comparison/kaggle_static01/received'
  receipt=root.parent/'receipt.json'
  hs=json.loads(receipt.read_text())['sha256']
 else:
  root=C/'results'/('crashtral-spec-'+tag.lower())
  receipt=C/'kaggle/state'/('receipt_'+tag.lower()+'.json')
  hs={k:v['sha256'] for k,v in json.loads(receipt.read_text())['files'].items()}
 keep[str(receipt)]=stat(receipt)
 for p in sorted(root.rglob('*')):
  if not p.is_file():continue
  k=str(p.relative_to(root))
  if p.suffix!='.pt':
   keep[str(p)]=stat(p);continue
  h=hs[k]
  model=p.with_name('model.pt')
  assert p.name in ['model.pt','last.pt','best.pt']
  if model in selected:
   r=selected[model]
   assert r['capture']==tag and hs[str(model.relative_to(root))]==r['model_sha256']
   if tag=='R18' or p==model:
    keep[str(p)]=stat(p);continue
   name=str(p.relative_to(J))
   zi=Z[r['archive']].getinfo(name)
   chk(p,h,zi)
   add(p,'resume_'+tag,h,r['archive']+'!'+name)
  else:
   assert tag=='R15' and M[k]['sha256']==h
   chk(p,h)
   add(p,'R15_recovered',h,'kaggle_archive/r14/'+k)
 print(tag,collections.Counter(t['group'] for t in removed),flush=True)
assert collections.Counter(x['group'] for x in removed)=={'upload_zip':11,'R15_recovered':105,'resume_R15':8,'resume_R16':32,'resume_R17':30,'resume_S01':24}
assert len({x['path'] for x in removed})==210 and not set(keep)&{x['path'] for x in removed}
print('verified total',sum(x['stat'][-1]*512 for x in removed)/2**30,flush=True)
P('cae_checked.json').write_text(json.dumps(dict(removed=removed,keep=keep)))
