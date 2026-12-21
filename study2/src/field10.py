"""Read only QC-accepted Windows H3D responses. No job submission, disk writes or solver calls on PC."""

from pc_link import (
    P,
    pc,
    cmd,
    base,
    sha,
    commit,
    rd,
    record,
    rows,
    dump,
    now,
    json,
    subprocess,
    os,
    time,
    sys,
)
import numpy as np
from pathlib import Path

R = P(__file__).resolve().parents[1]
reader = R.parent / "event_010209/src/h3reader.py"
out = R / "out/field10"
preflight = """
import psutil
mem=psutil.virtual_memory().available/2**30
busy=any(any(w in (r.info['name'] or '').lower() for w in ['engine_win64','starter_win64']) for r in psutil.process_iter(['name']))
print(json.dumps([mem,busy]))
"""

decode = r"""
import io,psutil
oc=P('C:/SourceCodes/.tools/opencourant-20261011/win64/OpenCourant')
root=v.parents[1]/'Phase02/geometry_v2'/packet/'source'
dst=root.parent/'runs'/k
assert psutil.virtual_memory().available/2**30>=3.35
with (dst/(k+'.h3d')).open("rb") as stream:
 assert hashlib.file_digest(stream,"sha256").hexdigest()==checksum
assert sha(dst/(k+'.k'))==deck
assert get(dst/'receipt.json')['accepted']
start(k,"runs")
callback()
assert kinds[2]=='Displacement' and times[0]==0 and times[-1]>=59.999
assert np.min(np.diff(times))>0 and np.max(np.diff(times))<.51
target=np.arange(121,dtype=float)*.5
j=np.minimum(np.searchsorted(times,target),len(times)-1)
indices=np.maximum(0,j-1)
frames={}
for m in sorted(set(j.tolist()+indices.tolist())):
 ds.clear()
 api("ReadDatasets",sims[m],sc[0])
 q,=[z for z in ds if z[8]==2]
 invoke('Hyper3DReadDatasetData',[P0,U,U,U,P0],[f,*q[-3:],None])
 ids,u=arrays.pop()
 assert u.shape[1]==3 and np.isfinite(u).all()
 order=np.argsort(ids)
 assert (ids[order[:n]]==np.arange(1,n+1)).all()
 frames[m]=u[order[:n]]
api("ImportClose")
def at(t,l,r):
 if t==0:return frames[0]
 assert times[l]<=t<=times[r]+.001
 a=min(1.,(t-times[l])/(times[r]-times[l]))
 return frames[l]+a*(frames[r]-frames[l])
values=np.stack([at(t,l,r)for t,l,r in zip(target,indices,j)])
assert np.abs(values[0]).max()<1e-4
stream=io.BytesIO()
np.savez_compressed(stream,displacement=values,ts=target,native=times,h3d=checksum,deck=deck)
sys.stdout.buffer.write(stream.getvalue())
"""


def extract(packet, k, check):
    src = R / "out/decks" / k
    m = rd(src / (k + ".json"))
    assert check["accepted"] and not check["needs_extension"] and check["completed"]
    opts = dict(
        packet=packet,
        k=k,
        n=m["nodes"],
        checksum=check["h3d"],
        deck=sha(src / (k + ".k")),
    )
    code = (
        base
        + "\noc=P('C:/SourceCodes/.tools/opencourant-20261011/win64/OpenCourant')\n"
        + reader.read_text()
        + "\n"
        + "\n".join(f"{key}={v!r}" for key, v in opts.items())
        + "\n"
        + decode
    )
    target = out / (k + ".npz")
    if not target.exists():
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as f:
            subprocess.run(cmd, input=code.encode(), stdout=f, check=True, timeout=900)
        with np.load(tmp) as data:
            assert data["displacement"].shape == (121, m["nodes"], 3)
            assert (
                str(data["h3d"]) == check["h3d"] and str(data["deck"]) == opts["deck"]
            )
            assert np.all(np.diff(data["ts"]) == 0.5)
        tmp.replace(target)
    with np.load(target) as data:
        u = data["displacement"]
        assert str(data["h3d"]) == check["h3d"] and str(data["deck"]) == opts["deck"]
        assert np.isfinite(u).all() and abs(u[0]).max() < 0.0001
        # Corroborate the nominally rigid tool's H3D DZ with its fine FE time-history channel.
        result = (
            R
            / "out"
            / ("pc_01" if packet == "P2_GEO01" else "pc_val10")
            / k
            / "history.npz"
        )
        assert sha(result) == check["history"]
        a = np.load(result)["a"]
        delta = float(
            np.max(
                abs(
                    u[:, m["impactor_node"] - 1, 2]
                    - np.interp(data["ts"], a[:, 0], a[:, 1])
                )
            )
        )
        assert delta < 0.1, (k, delta)
        dump(out / (k + ".json"), dict(sha=sha(target), tool_error_mm=delta, **opts))
        print(now(), k, delta, flush=True)


if __name__ == "__main__":
    cfg = dict(
        split=sha(R / "conf/split.csv"),
        reader=sha(reader),
        commit=commit(R),
        code=sha(P(__file__)),
        train_val_only=True,
    )
    if not (out / "run.json").exists():
        record(out, cfg)
    else:
        assert rd(out / "run.json")["config"] == cfg
    alloc = [
        r
        for r in rows(R / "conf/split.csv")
        if r["case"] in ("01", "02") and r["split"] in ("train", "val")
    ]
    assert len(alloc) == 80 and len({r["key"] for r in alloc}) == 80
    while not (out / "STOP").exists():
        todo = []
        for r in alloc:
            k = r["key"]
            if (out / (k + ".json")).exists():
                continue
            train = r["split"] == "train"
            receipt = (
                R / "out" / ("pc_01" if train else "pc_val10") / k / "verified.json"
            )
            if receipt.exists():
                todo.append(("P2_GEO01" if train else "P2_VAL10", k, rd(receipt)))
        if not todo:
            if all((out / (r["key"] + ".json")).exists() for r in alloc):
                break
            time.sleep(180)
            continue
        try:
            mem, busy = json.loads(pc(preflight))
        except Exception:
            time.sleep(180)
            continue
        if busy or mem < 3.5:
            print(now(), "RAM/FE", mem, busy, flush=True)
            time.sleep(180)
            continue
        extract(*todo[0])
