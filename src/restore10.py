"""Rejoin the verified E09 recovery archives without changing the original split."""
from context import *
import tarfile
r=V/"out/review10/raw"
idx=V/"conf/index.csv"
plan=rd(r/'run.json')['config']
assert sha(idx)==plan['index']
selected=[a for a in rows(idx) if a['run_id'][:3] in plan['source'] and a['split'] in plan['splits']]
def paths(a):
    return r/a['example']/(a['run_id']+'.zarr')
missing=[a for a in selected if not paths(a).exists()]
assert len(missing)==11 and all(a['run_id'].startswith("E09_") for a in missing)
archives={}
for a in missing:
    t=V/"out/recovery"/(a['run_id']+'.tar')
    archives[t]=sha(t)
    assert archives[t]==rd(t.with_suffix('.json'))['archive_sha']
record(r/'rejoin',dict(split=sha(idx),sources={t.name:h for t,h in archives.items()}))
for a,t in zip(missing,archives,strict=True):
    with tarfile.open(t) as tf:
        for m in tf:
            assert (m.isdir() or m.isfile()) and (r/m.name).is_relative_to(paths(a))
            tf.extract(m,r,filter="data")
assert {paths(a) for a in selected}==set(r.glob("E*/*.zarr"))
table(r/"index.csv",selected)
dump(r/"ready.json",dict(index=sha(r/"index.csv"),selection="train and val only",count=len(selected)))
print(len(selected),len(missing))

