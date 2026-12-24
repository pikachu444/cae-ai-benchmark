from audit_archive import *
from drive_archive import remote_items
def getlist():
 return data()+[L/'00_README.txt',L/'01_Model_index.csv']
def write_sums():
 paths=getlist()
 assert all(p.exists() for p in paths)
 hs=hashes(paths)
 assert len(hs)==16
 out=L/'10_SHA256SUMS.txt'
 src=''.join(hs[n]['sha256']+'  '+n+'\n' for n in sorted(hs))
 if not out.exists():
  with out.open('x') as f:f.write(src)
 assert src==out.read_text()
 hashes([out])
def check():
 local={x['name']:x for x in map(json.loads,(D/'hashes.jsonl').read_text().splitlines())}
 remote=remote_items()
 target=getlist()+[L/'10_SHA256SUMS.txt']
 assert set(remote).issubset(p.name for p in target)
 checked=[]
 for p in target:
  n=p.name
  if n not in remote:print('absent',n);continue
  if n not in local:print('pending SHA',n);continue
  x=remote[n]
  assert local[n]['stat']==[p.stat().st_size,p.stat().st_mtime_ns] and x['Size']==p.stat().st_size
  assert x['Hashes']['sha256']==local[n]['sha256'],n
  checked.append(n)
 print(len(checked),'SHA256 OK',len(remote),'remote',sum(x['Size'] for x in remote.values()),'bytes',round(sum(x['Size'] for x in remote.values())/2**30,3),'GiB')
 if len(checked)==17:print('COMPLETE',sum(x.get('files',0) for x in local.values()),'zip entries')
if __name__=='__main__':
 if 'seal' in sys.argv:write_sums()
 check()
