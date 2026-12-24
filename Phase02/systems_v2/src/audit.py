from pathlib import Path as P
import json,hashlib,os,csv,zipfile,itertools,collections
os.chdir(P(__file__).resolve().parents[1])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rec=[]
urls=['https://files.pine64.org/doc/PinePhone/PinePhone_and_Pro_case_asm.stp']
files=[P('../structures_v1/work/options/pine.stp')]
for id,tail in [('1385471','mph'),('1385491','mphbin'),('1385501','txt')]:
 f=next(P('raw').glob('*.'+tail))
 files.append(f);urls.append('https://www.comsol.jp/model/download/'+id+'/'+f.name)
for path,url in zip(files,urls):rec.append(dict(file=path.name,sha256=sha(path),url=url,bytes=path.stat().st_size))
assert rec[0]['sha256']==json.load(open('../structures_v1/work/options/manifest.json'))['pine.stp']['sha256']
z=zipfile.ZipFile(files[1]); assert z.testzip() is None and z.read('mesh1.mphbin')==P('work/mesh1.mphbin').read_bytes()
for key in ['09A','09B','10A','10B']:
 step=P('step/'+key+'.step')
 c=json.load(open('work/'+key+'.result.json'))
 rows=list(csv.DictReader(open(step.with_suffix('.csv'),encoding='utf-8-sig')))
 j=json.load(open('work/'+key+'.check.json'));a=sum(float(row['volume_mm3']) for row in rows);b=c['total']['volume_mm3']
 assert c['body_count']==len(rows)==j['solids'] and all(i['closed'] for i in c['bodies']) and not j['overlap'] and abs(a-b)<.00001
 rec.append(dict(file=step.name,sha256=sha(step),solids=len(rows),mm3_ocp=a,mm3_solidcraft=b))
P('work/manifest.json').write_text(json.dumps(rec,indent=2))
rows=list(csv.reader(open('work/pair_grid.csv',encoding='utf-8-sig')))[1:]
assert len(rows)==108
for key in ('09','10'):
 data=[i for i in rows if i[0]==key];a=collections.Counter();groups=set()
 for i in range(27):
  pair=[d for d in data if int(d[1])==i]
  assert len(pair)==2 and pair[0][2]=='A' and pair[1][2]=='B' and pair[0][3:6]==pair[1][3:6] and pair[0][8]==pair[1][8]
  levels=[i//9,(i//3)%3,i%3]
  role='train' if levels.count(0)!=2 else ('test' if 2 in levels else 'validation')
  a[role]+=1;groups.add(tuple(pair[0][3:6]))
  for r in pair:
   r.extend([key+'-D%02d'%i,role,'not_run','not_trained','not_verified'])
 assert len(groups)==27 and a=={'train':21,'test':3,'validation':3}
 head=['case','pair','layout']+(['pad_spacing_mm','reference_rail_width_mm','thickness_mm','actual_arm_x_width_mm'] if key=='09' else ['section_height_mm','thickness_mm','reference_width_mm','actual_width_mm'])+['solids','volume_mm3','protrusion_mm' if key=='09' else 'floor_clearance_mm','stage','group','proposed_role','fea','training','independent_test']
 with open('work/'+key+'_designs.csv','w',encoding='utf-8-sig') as f:csv.writer(f).writerows([head]+data)
 print(key,a, min(float(x[9]) for x in data),max(float(x[9]) for x in data))

