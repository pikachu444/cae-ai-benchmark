"""Read-only receipt check. Never load fields or response channels; return only hashes, dates and gate counts."""

import json
from release28 import HEADER, MARK, STAGE, verify, pc
from context import V, now, sha, rd, dump

OUT = V / "out/review35"
CHECK = r"""
from sims import qc
import re
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

assert __debug__
assert get(root/'release.json')==request and get(root/'prepared.json')==expected
assert digest(root/'release.json')==get(root/'consumer.json')['release']
assert request['digest']==expected['config_sha256']==digest(src/'manifest.json')
assert digest(packet)==expected['packet']
manifest=get(src/'manifest.json')
assert not manifest['score'] and digest(src/'sealedpc28.py')==manifest['worker']
assert digest(src/'tool28.py')==manifest['helper']
live=get(root/'live.json')
progress=get(root/'progress.json')
assert live['stage']=='sealed' and live['completed']==40 and live['scored']==progress['scored']==0
assert not (root/'STOP').exists()
assert len(manifest['jobs'])==len(progress['finished'])==40
assert {j['key'] for j in manifest['jobs']}==set(progress['finished'])
ok=dict(outputs=0,normal=0,energy=0,timestep=0,volume=0)
for item in manifest['jobs']:
    key=item['key']
    assert re.fullmatch(r'G0[12][a-f0-9]{7}',key)
    folder=root/'runs'/key
    assert digest(folder/'seal.json')==progress['finished'][key]
    seal=get(folder/'seal.json')
    assert seal['key']==key and seal['scored'] is False and seal['queue']==request['digest']
    assert seal['run']==digest(folder/'run.json')
    run=get(folder/'run.json')
    config=dict(input=item,programs=manifest['programs'],version=manifest['commit'],threads=2,queue=request['digest'],score=False)
    assert run['config']==config and run['config_sha256']==hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    for ext in ('k','json','rad'):
        assert digest(src/(key+'.'+ext))==item[ext]==digest(folder/(key+('_0001.rad' if ext=='rad' else '.'+ext)))
    names=[key+'.h3d',key+'T01',key+'_0001.out']
    assert set(seal['hashes'])==set(names)
    for n in names:
        assert (folder/n).stat().st_size>0 and digest(folder/n)==seal['hashes'][n]
        ok['outputs']+=1
    log=(folder/names[-1]).read_text('latin1')
    assert 'NORMAL TERMINATION' in log[-16384:] and 'ERROR TERMINATION' not in log
    ok['normal']+=1
    drop,err=qc._engine_metrics(log)
    ok['energy']+=int(all(v<0.05 for _,v in err))
    ok['timestep']+=int(drop<10)
    ok['volume']+=int(not re.search('NEGATIVE VOLUME',log,re.I))
assert get(root/'live.json')==live and get(root/'progress.json')==progress
assert get(root/'release.json')==request
print(json.dumps(dict(live_at=live['at'],stage=live['stage'],progress=progress,checks=ok,
 progress_sha=digest(root/'progress.json'),live_sha=digest(root/'live.json'),release_sha=digest(root/'release.json'),qc=sha(P(qc.__file__)))))
"""


def check():
    stage = verify()
    request = rd(MARK)
    result = json.loads(
        pc(
            "expected="
            + repr(stage)
            + "\nrequest="
            + repr(request)
            + "\n"
            + HEADER
            + CHECK,
            timeout=900,
        )
    )
    assert result["release_sha"] == sha(MARK)
    assert result["stage"] == "sealed" and len(result["progress"]["finished"]) == 40
    assert result["progress"]["scored"] == 0
    assert set(result["progress"]["finished"]) == {
        x["key"] for x in rd(STAGE / "manifest.json")["jobs"]
    }
    return result


if __name__ == "__main__":
    assert __debug__
    proof = check()
    path = OUT / "remote.json"
    if not path.exists():
        dump(path, dict(checked=now(), source=sha(__file__), evidence=proof))
    assert rd(path)["evidence"] == proof
    print(proof["checks"], proof["stage"], proof["live_at"])
