import sys,os,csv
from pathlib import Path as P
b=P(__file__).resolve().parents[1];sys.path.insert(0,str(b.parent/'systems_v2/src'))
import variants as q
q.m.out=b/'phone'
(q.m.out/'step').mkdir(exist_ok=True);(q.m.out/'work').mkdir(exist_ok=True)
rows=list(csv.DictReader(open(b.parent/'systems_v2/work/09_designs.csv',encoding='utf-8-sig')))
for row in rows:
 k='P%02d'%int(row['pair'])+row['layout']
 if int(row['pair'])==0 or (q.m.out/f'step/{k}.step').exists():continue
 q.phone(row['layout'],*[float(row[n]) for n in ['pad_spacing_mm','reference_rail_width_mm','thickness_mm']])
 assert abs(sum(v[3] for v in q.m.comps)-float(row['volume_mm3']))<1e-5
 q.m.export(k)

