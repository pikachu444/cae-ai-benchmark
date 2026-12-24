from series import *
import hashlib
def incomplete(tag):
 d=P('phone')/tag
 for pid in P('/proc').glob('[0-9]*'):
  try:
   assert (pid/'cwd').readlink()!=d.resolve()
  except OSError:pass
 assert not (d/'summary.json').exists() and not (d/'fe.dat').stat().st_size
 assert 'Job finished' not in (d/'run.log').read_text() and not (d/'cost.txt').stat().st_size
 assert hashlib.sha256((d/'fe.inp').read_bytes()).hexdigest()==json.loads((d/'mesh.json').read_bytes())['inp']
 partial=P('interrupted')/tag;partial.parent.mkdir(exist_ok=True)
 assert not partial.exists()
 d.rename(partial)
 d.mkdir()
 for f in ['mesh.npz','mesh.json','fe.inp']:shutil.copyfile(partial/f,d/f)
 print('verified uncompleted input',tag,time.ctime(),flush=True)
 while mem()<3.05:time.sleep(8)
 l.solve(tag)
 r=p.one(d)
 print('OK',tag,r['grid_um'],r['rfZ_N'],r['minQ'],time.ctime(),flush=True)
if __name__=='__main__':
 side=sys.argv[1]
 for i in range(19,27):
  lab='P%02d'%i+side
  tag=lab+'_L4_H30'
  d=P('phone')/tag
  if (d/'summary.json').exists():continue
  if d.exists():incomplete(tag)
  else:run(lab)
