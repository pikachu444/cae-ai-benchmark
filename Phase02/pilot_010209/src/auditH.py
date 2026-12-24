from pc import *
script=r"""
from pathlib import Path as P
from sims import qc,history
import json,shutil,hashlib
d=P("C:/SourceCodes/CAE-AI-Benchmark/Phase02/pilot_010209/D02A0H")
m=d/'audit_v1'
m.mkdir(exist_ok=True)
for p in d.iterdir():
 if p.is_file() and p.suffix in ('.out','.rad','.vtk','.json','.k') and p.name not in ['result.json','accepted.json']:
  if not (m/p.name).exists():shutil.copyfile(p,m/p.name)
p=d/'D02A0HT01.csv'
head,tail=p.read_bytes().split(b'\n',1)
a=b'two_stage_single_cell';assert head.count(a)==18
out=head.replace(a,b'box_group_1',9).replace(a,b'box_group_2')+b'\n'+tail
(m/p.name).write_bytes(out)
assert out.split(b'\n',1)[1]==tail
deck=m/'D02A0H.k';meta=json.loads(deck.with_suffix('.json').read_bytes())
r=json.loads((d/'result.json').read_bytes())
r.pop('exception')
r.update(qc=qc.evaluate(m,meta),history=history.export_history(deck,meta),map=history.check_mapping(deck,meta),rows_sha256=hashlib.sha256(tail).hexdigest())
(m/'resolved.json').write_text(json.dumps(r))
print(json.dumps(r))
"""
r=json.loads(pc(script).splitlines()[-1])
(base/'sensitivity/D02A0H/resolved.json').write_text(json.dumps(r,indent=2))
print(r['qc'],r['map'])
