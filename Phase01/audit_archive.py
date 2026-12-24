from package import *
import time
L=D/'files'
blobs=['02_Code_reports_evidence','03_OpenCourant_decks','04_Dynamic_data','04_Static_data','05_Dynamic_R15','05_Dynamic_R16','05_Dynamic_R17','05_Dynamic_R18','05_PC_models','05_Static_S01','06_CHiDeNN_results']
def data():
 items=[R/'CAE_comparison.html',R/'CAE_comparison.md',L/'CAE_comparison.pdf']+[L/(n+'.zip') for n in blobs]
 return items
def hashes(items):
 cached={}
 cache=D/'hashes.jsonl'
 if cache.is_file():
  for x in cache.read_text().splitlines():
   v=json.loads(x);cached[v['name']]=v
 records={}
 for p in items:
  if not p.exists():continue
  stamp=[p.stat().st_size,p.stat().st_mtime_ns]
  name=p.name
  if name not in cached or stamp!=cached[name]['stat']:
   res={'name':name,'stat':stamp,'sha256':hashf(p)}
   if p.suffix=='.zip':
    with zipfile.ZipFile(p) as z:
     names=z.namelist();assert len(names)==len(set(names)) and all('..' not in P(n).parts and not P(n).is_absolute() for n in names)
     res['files']=len(names)
   with cache.open('a') as f:f.write(json.dumps(res)+'\n')
   cached[name]=res
   print('sealed',name,flush=True)
  records[name]=cached[name]
 return records
if __name__=='__main__':
 print('local',len(hashes(data())))

