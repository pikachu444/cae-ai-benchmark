"""Offline checks of the built kernel."""
import base64,hashlib,io,json,re,subprocess,sys,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent/'ref'
src=(P/'out/train.py').read_text()
subprocess.run([sys.executable,str(P/'build_probe.py')],check=True,stdout=subprocess.DEVNULL)
assert src==(P/'out/train.py').read_text(),'not reproducible'
z=zipfile.ZipFile(io.BytesIO(base64.b64decode(re.search(r'b64decode\("([^"]+)"\)',src).group(1))))
h=json.loads((R/'hashes.json').read_text())
for n in z.namelist():
    if n in h:assert hashlib.sha256(z.read(n)).hexdigest()==h[n],n
specs=[json.loads(z.read(n)) for n in z.namelist() if n.startswith('spec')]
sealed=0
for b in specs:
    (j,)=b['plan']['jobs'].values();ex=j['spec']['ex'];m=b['app']['examples'][ex]
    assert not set(m['train'])&set(m['val']) and set(m['files'])=={ex+'.pt'}|{v+'.pt' for v in m['train']+m['val']}
    assert all(z.namelist().count(k)==1 for k in b['files'])
w=z.read('worker_nemo.py').decode();e=(R/'long42/entry.py').read_text().splitlines()
allowed={'trial = runner16.materialize(cases, spec, "cuda", {"geometry": meta["geometry"]})','dict(id=key, spec=spec, updates=N, machine=PC, commit=app["commit"], config_sha256=config,'}
core=w[w.index('    import runner16'):w.index("    if brief:")]+w[w.index('    def score(ids'):w.index("if __name__=='__main__'")]
diff=[l for l in core.splitlines() if l.strip() and l not in e and l.strip() not in allowed]
assert not diff,diff
m=json.loads((P/'out/kernel-metadata.json').read_text())
assert m['is_private'] and not m['enable_internet'] and m['enable_gpu']
print('ok',len(specs),'runs',len(z.namelist()),'files')
