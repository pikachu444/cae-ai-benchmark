from pc import *
import numpy as np,io,time,csv
def fetch(label):
 d=base/'dyn'/label;dest=d/'samples.npz'
 if dest.exists():return
 mark=d/('resolved.json'if label=='D02A0' else 'result.json')
 if not mark.exists():return
 r=json.loads(mark.read_bytes());assert r['qc']['passed'] and 'map'in r
 code='label='+repr(label)+'\nexpected='+repr(r['sha'])+'\n'+(base/'src/pullpc.py').read_text()
 blob=base64.b64decode(pc(code,wait=160).splitlines()[-1]);z=np.load(io.BytesIO(blob))
 assert abs(z['h'][:,2].max()-r['history']['peak_force_kN'])<1.e-4
 print(label,z['u'].shape,z['travel_diff_mm'],z['xyz_diff_mm'],flush=True)
 with open(dest,'xb')as f:f.write(blob)
if __name__=='__main__':
 for label in sys.argv[1:] or [r['label'] for r in csv.DictReader(open('dyn/manifest.csv'))]:fetch(label)
