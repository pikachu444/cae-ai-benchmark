from pc import *
import numpy as np,io
for tag in ['D02A0H','D02A6H']:
 src=r"""
import io,json,base64,zlib
from pathlib import Path
from sims import history,qc
d=Path("C:/SourceCodes/CAE-AI-Benchmark/Phase02/pilot_010209")/tag
if tag=='D02A0H':d=d/'audit_v1'
deck=d/(tag+'.k')
m=json.loads(deck.with_suffix('.json').read_bytes())
rad=(d/(tag+'_0001.rad')).read_text('latin1')
interval=float(rad.split('/TFILE/4')[1].strip().splitlines()[0].split()[-1])
assert interval==0
m['history_ms']=interval
r=dict(mapped=history.check_mapping(deck,m),qc=qc.evaluate(d,m),deck_interval=interval,requested=.005)
data=qc.read_history(d/(tag+'T01.csv'))
_,momentum,_=qc.impactor_motion(data,m)
a='\n'.join(f"{row['time']},{p},{row['INTERNAL ENERGY']}"for row,p in zip(data,momentum))
print(json.dumps(r));print(base64.b64encode(zlib.compress(a.encode())).decode())
"""
 r,raw=pc('tag='+repr(tag)+'\n'+src).splitlines()[-2:]
 report=json.loads(r)
 b=zlib.decompress(base64.b64decode(raw))
 h=np.loadtxt(io.BytesIO(b),delimiter=',')
 t,p,e=h.T;assert np.diff(t).min()>0 and t[-1]>=6. and report['qc']['passed']
 report.update(rows=len(h),dt_min=float(np.diff(t).min()),dt_max=float(np.diff(t).max()),ie_end=float(e[-1]))
 for dt in [.005,.01,.05,.1]:
  x=np.arange(round(6/dt)+1)*dt
  f=np.diff(np.interp(x,t,p))/dt
  report[str(dt)]=[float(f.max()),float(x[np.argmax(f)+1])]
 d=base/'sensitivity'/tag
 (d/'history_p.csv').write_bytes(b)
 (d/'audit.json').write_text(json.dumps(report,indent=1))
 print(tag,report['rows'],report['dt_max'],report['0.005'],report['0.05'],flush=True)
