from audit_archive import *
def make():
 rows=[]
 for v in read(R/'dynamic_verified.csv'):
  cap=v['capture']
  archive='05_PC_models.zip' if cap=='PC' else '05_Dynamic_'+cap+'.zip'
  folder=('crashtral-study/' if cap=='PC' else 'crashtral/')+v['source'].replace(chr(92),'/')
  rows.append(['dynamic',v['example'],v['model'],v['test_cases'],v['training_round'],cap,v['stopped_by'],archive,folder+'/model.pt',v['model_sha256']])
 for v in read(R/'independent_static.csv'):
  folder='crashtral/comparison/kaggle_static01/received/runs/'+v['model']+'_specialist_'+v['example']
  rows.append(['static',v['example'],v['model'],v['test_cases'],'S01','S01',j(P(folder)/'run.json')['stopped_by'],'05_Static_S01.zip',folder+'/model.pt',v['model_sha256']])
 assert len(rows)==len(set((x[0],x[1],x[2]) for x in rows))==72
 assert [sum(int(x[3]) for x in rows if x[0]==t) for t in ['dynamic','static']]==[708,480]
 missing=[]
 for arch in sorted(set(row[7] for row in rows)):
  if not (L/arch).exists():
   missing.append(arch)
   continue
  selected=[row for row in rows if row[7]==arch]
  with zipfile.ZipFile(L/arch) as z:
   ns=set(z.namelist())
   assert {row[8] for row in selected}==set(n for n in ns if n.endswith('/model.pt'))
   for row in selected:
    parent=row[8].rsplit('/',1)[0]+'/'
    for name in ['model.pt','best.pt','last.pt','run.json','test.json','val.json','metrics.jsonl']+(['predictions.npz'] if row[0]=='static' else []):
     assert parent+name in ns and z.getinfo(parent+name).file_size>0,parent+name
    assert json.loads(z.read(parent+'run.json'))['stopped_by']==row[6]
  print(arch,len(selected),'OK')
 print('missing',missing)
 if missing:return
 p=L/'01_Model_index.csv'
 if not p.exists():
  with p.open('x',newline='',encoding='utf-8-sig') as f:
   w=csv.writer(f)
   w.writerow(['track','example','model','test_cases','training_round','capture','stopped_by','archive','model_path','model_sha256'])
   w.writerows(rows)
 assert len(read(p))==72
 print('OK',collections.Counter(x[6] for x in rows))
if __name__=='__main__':make()
