from pc import *
import time
for label in sys.argv[1:]:
 d=base/'sensitivity'/label
 assert not (d/'request.json').exists(),label
 src=(base/'src/onpc.py').read_text()
 files={}
 for suf in ['.k','.json']:
  a=(d/(label+suf)).read_bytes();files[suf]=[base64.b64encode(zlib.compress(a)).decode(),hashlib.sha256(a).hexdigest()]
 with open(d/'request.json','x') as w:json.dump(dict(label=label,at=time.time(),sha=files['.k'][1]),w)
 print('sending',label,flush=True)
 b=pc('label='+repr(label)+'\nfiles='+repr(files)+'\n'+src,wait=960)
 r=json.loads(b.splitlines()[-1]);print(label,str(r)[:860],flush=True)
 assert r['sha']==files['.k'][1]
 (d/'result.json').write_text(json.dumps(r,indent=1))
 if not r.get('qc',{}).get('passed') or 'map' not in r:break
