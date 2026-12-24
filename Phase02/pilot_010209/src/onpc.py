from pathlib import Path
import hashlib,os,sys,json,base64,zlib,shutil,subprocess,time
import psutil
from sims import pilot,qc,history
root=Path('C:/SourceCodes/CAE-AI-Benchmark/Phase02/pilot_010209')
d=root/label
if d.exists():raise RuntimeError('already exists; no resubmit')
assert shutil.disk_usage('C:/').free>12*2**30
if psutil.virtual_memory().available<1.2*2**30:raise RuntimeError('low RAM')
d.mkdir(exist_ok=False,parents=True)
for suf,pair in files.items():
 raw=zlib.decompress(base64.b64decode(pair[0]));assert hashlib.sha256(raw).hexdigest()==pair[1];(d/(label+suf)).write_bytes(raw)
deck=d/(label+'.k'); meta=json.loads(deck.with_suffix('.json').read_bytes())
report=dict(label=label,sha=files['.k'][1],start=time.time(),free_mib=psutil.virtual_memory().available//2**20)
(d/'accepted.json').write_text(json.dumps(report))
try:
 res=pilot.launch(deck,threads=4);report['timing']=res
 report['qc']=qc.evaluate(d,meta)
 if report['qc']['termination']=='normal':
  report['history']=history.export_history(deck,meta)
  report['map']=history.check_mapping(deck,meta)
except Exception as e:report['exception']=repr(e)
report['end']=time.time()
(d/'result.json').write_text(json.dumps(report))
print(json.dumps(report))
