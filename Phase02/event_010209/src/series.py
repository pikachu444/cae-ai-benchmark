import layer as l,post as p,sys,os,time,json,csv,traceback,shutil
from pathlib import Path as P
def mem():
 return int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0])/1024**2
def run(lab):
 tag=lab+'_L4_H30';d=P('phone')/tag
 old=l.base.parent/'reliability_010209'/'phone'/tag
 if (old/'summary.json').exists():
  assert (old/'sensor.npy').exists()
  if not d.exists():d.symlink_to(old,target_is_directory=True)
  print('reuse',tag,flush=True)
  return
 if (d/'summary.json').exists():return
 assert not d.exists()
 assert shutil.disk_usage('.').free>10*2**30
 while mem()<1.6:time.sleep(8)
 l.make(tag)
 while mem()<3.05:time.sleep(8)
 l.solve(tag)
 r=p.one(d)
 print('OK',tag,r['grid_um'],r['rfZ_N'],r['minQ'],time.ctime(),flush=True)
if __name__=='__main__':
 rows=list(csv.DictReader(open('../systems_v2/work/09_designs.csv',encoding='utf-8-sig')))
 for r in rows:
  if r['layout']!=sys.argv[1]:continue
  lab='P%02d'%int(r['pair'])+r['layout']
  try:run(lab)
  except Exception:print('HOLD',lab,flush=True);traceback.print_exc()
