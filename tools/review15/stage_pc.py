"""Idempotent private file transport only. No queue or training calls."""

from context import V, sha, dump, rd, now, commit
from pc_link import pc
from pathlib import Path
import base64, hashlib

R = V / "out/review10"
ROOT = V / "out/review15/pc"
REMOTE = "P1_E8_15"
GATE = R / "datasets/thermal"
TAG = "2f800bc07b39c3ad4a6424692225a6a0e5752fc6"


def send(path, name):
    assert Path(name).name == name and name.isascii()
    h = sha(path)
    intro = (
        f"p=v/{REMOTE!r};p.mkdir(exist_ok=True);f=p/{name!r};t=f.with_suffix('.part')\n"
    )
    offset = int(
        pc(
            intro
            + """if f.exists():
 assert sha(f)==%r
 print(-1)
else: print(t.stat().st_size if t.exists() else 0)
"""
            % h
        )
    )
    if offset == -1:
        return h
    with path.open("rb") as stream:
        stream.seek(offset)
        while data := stream.read(2 * 1024**2):
            chunk = base64.b64encode(data).decode()
            code = (
                intro
                + f"""
with t.open('ab') as f1:
 assert f1.tell()=={offset}
 f1.write(base64.b64decode({chunk!r}))
 print(f1.tell())
"""
            )
            offset += len(data)
            assert int(pc(code, 180)) == offset
            print(now(), name, offset, flush=True)
    assert (
        pc(intro + f"assert sha(t)=={h!r} and not f.exists();t.rename(f);print(sha(f))")
        == h
    )
    return h


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = rd(GATE / "receipt.json")
    blob = GATE / "files" / manifest["blob"]
    (wheel,) = (V / "out/review9/pc-wheel").glob("*.whl")
    assert (
        sha(blob) == manifest["sha256"]
        and sha(R / "thermal/ready.json") == manifest["manifest"]
    )
    assert (
        sha(wheel) == "d30e57c72013c2a4fe441c2fcb8e77b14e152ad48b5464858e07e2ad9fbfceff"
    )
    assert not (R / "cae-main-thermal-v10").exists()
    names = {
        n: send(f, n)
        for f, n in (
            (blob, "thermal.zip"),
            (wheel, "scipy.whl"),
            (R / "thermal/ready.json", "ready.json"),
        )
    }
    print(
        pc(
            f"p=v/{REMOTE!r}\n"
            + """
import zipfile,psutil
assert not (p/'once.json').exists()
for name,folder in [('thermal.zip','inputs'),('scipy.whl','vendor')]:
 root=p/folder
 with zipfile.ZipFile(p/name) as z:
  for n in z.namelist():assert (root/n).resolve().is_relative_to(root.resolve())
  z.extractall(root)
ready=get(p/'ready.json')
assert len(ready)==201 and all(sha(p/'inputs'/n)==h for n,h in ready.items())
print(len(ready),psutil.virtual_memory().available/2**30)
""",
            240,
        )
    )
    dump(
        ROOT / "staged.json",
        dict(files=names, at=now(), transport=sha(__file__), commit=commit()),
    )
