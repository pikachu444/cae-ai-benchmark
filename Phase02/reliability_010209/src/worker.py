import numpy as np
from sims import qc
def collect(k,d):
 summary=json.loads((d/'input.json').read_bytes())
 lg=(d/(k+'_0001.out')).read_text('latin1')
 assert 'NORMAL TERMINATION' in lg and 'ERROR TERMINATION' not in lg,lg[-1000:]
 f=d/(k+'.h3d');raw=f.read_bytes()
 assert b'Max_Displacement' in raw and b'Maximum Contact Forces Over time' in raw
 frames=[s.strip()for s in lg.splitlines() if 'FRAME='in s and 'H3D' in s]
 cycles=int(re.search(r'TOTAL NUMBER OF CYCLES\s*:\s*(\d+)',lg)[1])
 hist=d/(k+'T01')
 if not (d/(hist.name+'.csv')).exists():assert run(d,'th_to_csv',[hist.name])==0
 fp=d/(hist.name+'.csv')
 if k=='D02A0':
  h,t=fp.read_bytes().split(b'\n',1)
  assert h.count(b'two_stage_single_cell')==18
  h=h.replace(b'two_stage_single_cell',b'box_group_1',9).replace(b'two_stage_single_cell',b'box_group_2')
  fp=d/'unique.csv'
  if not fp.exists():fp.write_bytes(h+b'\n'+t)
 rows=qc.read_history(fp)
 m=json.loads((root/k/(k+'.json')).read_bytes())
 node=m['impactor_node'];mass=m['params']['mass']
 keys=['time']+[f'DATABASE_HISTORY_NODE {node} '+s for s in ['DZ','VZ','AZ']]+[next(x for x in rows[0] if x.startswith('TH-INTER 2 ')and x.endswith(s))for s in [' FNZ',' FTZ']]+['ADDED MASS','INTERNAL ENERGY','KINETIC ENERGY','CONTACT ENERGY','HOURGLASS ENERGY','TIME STEP']
 a=np.array([[r[x]for x in keys]for r in rows])
 assert np.isfinite(a).all()
 t,u,v,az,fn,ft=a.T[:6];delta=np.diff(t)
 assert t[-1]>=6.045 and delta.min()>0 and delta.max()<.003
 fa=mass*az; fv=mass*np.diff(v)/delta;fc=-np.diff(fn+ft)/delta
 im=fa.argmax()
 summary.update(k=k,cycles=cycles,count=len(t),tlast=t[-1],dt=delta.max(),peak=fa[im],time=t[im],mom=fv.max(),contact=fc.max(),corr=np.corrcoef(fc,fa[1:])[0,1],added=abs(a[:,6]).max(),mass=mass,h3d=sha(f),frames=len(frames),last=frames[-1],size=len(raw),keys=keys,finalSpeed=v[-1])
 report={'summary':summary,'array':base64.b64encode(zlib.compress(a.astype('<f8').tobytes(),3)).decode()}
 (d/'extracted.json').write_text(json.dumps(summary))
 print(json.dumps(report))
if action=='run':
 deck=f"""/H3D/DT
0 0.05
/H3D/NODA/DIS
/H3D/NODA/DIS/TMAX
/H3D/NODA/CONT/TMAX
/RUN/{k}/1/
6.05
/TFILE/4
0
/STOP
0 0 0 1 1
/PARITH/OFF
/TH/TITLE
"""
 d,rc=fresh(k,folder,deck)
 assert rc==0,(d/'engine.log').read_text('latin1')[-550:]
else:d=out/folder/k
collect(k,d)
