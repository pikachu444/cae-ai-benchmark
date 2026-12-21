"""One approved E8 slot after a verified Windows code-page failure at construction."""

import json
import secrets
from context import sha, dump, rd, now, commit
from pc_link import pc
import dispatch_pc as d
from protocol7 import json_sha


def recover():
    before = d.ROOT
    assert d.allowed()
    first = rd(before / "manifest.json")
    spec = first["plan"]["jobs"][0]
    pid = rd(before / (spec["id"] + ".exit.json"))
    assert pid["code"] == 1 and pid["job"] == spec["id"]
    old = d.REMOTE
    d.REMOTE = old + "_UTF8"
    d.ROOT = before / "utf8"
    d.ROOT.mkdir()
    d.INTRO = f"p=v/{d.REMOTE!r}\n"
    approval = (
        d.INTRO
        + f"prev=v/{old!r};j={pid['job']!r};pid={pid['pid']!r}\n"
        + """
import psutil
assert not psutil.pid_exists(pid) and get(prev/'tick.json')['step']==0
assert not (prev/(j+'.pt')).exists() and not list((prev/j).glob('*.pt'))
assert (prev/'STOP').exists() and get(prev/j/'issue.json')['error']=='UnicodeDecodeError'
assert 'trial = materialize(' in (prev/(j+'.log')).read_text(errors='replace')
assert psutil.virtual_memory().available>=3*2**30 and not p.exists()
p.mkdir()
for name in ['app','vendor','inputs']:
 shutil.copytree(prev/name,p/name)
for name in ['worker_pc.py','ready.json','thermal.zip','scipy.whl']:
 shutil.copy2(prev/name,p/name)
print(json.dumps(get(prev/j/'issue.json')))
"""
    )
    failure = json.loads(pc(approval, 240))
    dump(
        d.ROOT / "failure_before_update.json",
        dict(at=now(), previous=pid, reason=failure, commit=commit()),
    )
    first["session"] = secrets.token_hex(16)
    first["plan"].update(
        run_id=secrets.token_hex(16), controller=commit(), encoding="utf8"
    )
    dump(d.ROOT / "manifest.json", first)
    file = d.ROOT / "manifest.json"
    h = sha(file)
    assert (
        pc(
            d.INTRO
            + f"(p/'manifest.json').write_bytes(bytes.fromhex({file.read_bytes().hex()!r}))\n"
            + """
for n,digest in get(p/'manifest.json')['sources'].items():assert sha(p/n)==digest,n
for n,digest in get(p/'ready.json').items():assert sha(p/'inputs'/n)==digest
print(sha(p/'manifest.json'))
""",
            240,
        )
        == h
    )
    dump(
        d.ROOT / "app_ready.json",
        dict(at=now(), manifest=h, config=json_sha(first["plan"])),
    )
    dump(
        d.ROOT / "reservation.json",
        rd(before / "reservation.json") | dict(owner=d.REMOTE),
    )
    assert d.allowed()
    d.run(existing=True)


if __name__ == "__main__":
    try:
        recover()
    except BaseException as error:
        dump(d.ROOT / "utf8_issue.json", dict(at=now(), reason=str(error)[:240]))
        raise
