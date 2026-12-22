"""Transfer once over the existing SSH path. Dispatch only after the detached GPU comparison."""

import base64
import fcntl
import json
import sys
import time
import traceback
from context import V, sha, rd, commit, dump, now
from impact28 import STAGE, PACK, WORKER
from pc_link import pc

RECEIPT = STAGE / "received.json"
MARK = STAGE / "launch.json"
CONT = V / "out/review29/continuation"
GLOBAL = V / "out/review29/global.json"
HEADER = """
root=v.parents[1]/'Phase02/geometry_v2/P2_HOLD28'
src=root/'source'
packet=root/'P2_HOLD28.zip'
"""
CHECK = """
assert sha(packet)==expected['packet']
assert sha(src/'manifest.json')==expected['config_sha256']
assert sha(src/'sealedpc28.py')==get(src/'manifest.json')['worker']
assert not any((root/f).exists() for f in ('release.json','consumer.json','STOP','runs','live.json'))
assert subprocess.check_output([sys.executable,'-Bu',str(src/'sealedpc28.py'),'--check',expected['config_sha256']],cwd=root,timeout=120).strip()==b'40'
"""


def verify():
    expected = rd(STAGE / "run.json")
    assert sha(STAGE / "manifest.json") == expected["config_sha256"] and expected[
        "packet"
    ] == sha(PACK)
    assert rd(STAGE / "manifest.json")["worker"] == sha(WORKER)
    return expected


def stage():
    assert not RECEIPT.exists()
    expected = verify()
    state = pc(HEADER + "print('prepared' if root.exists() else 'absent')")
    assert state in ("prepared", "absent")
    command = "expected=" + repr(expected) + "\n" + HEADER
    if state == "absent":
        command += (
            "import zipfile\nblob="
            + repr(base64.b64encode(PACK.read_bytes()).decode())
            + """
assert not root.exists()
root.mkdir(exist_ok=False)
with packet.open('xb') as f:f.write(base64.b64decode(blob))
assert sha(packet)==expected['packet']
with zipfile.ZipFile(packet) as archive:
 names=archive.namelist()
 assert len(names)==len(set(names))==123 and all(P(n).name==n for n in names)
 archive.extractall(src)
"""
        )
    command += (
        CHECK
        + """
if not (root/'prepared.json').exists():
 with (root/'prepared.json').open('x') as f:json.dump(expected,f)
assert get(root/'prepared.json')==expected
print(json.dumps(dict(checked=40,packet=sha(packet),manifest=sha(src/'manifest.json'),started=False)))
"""
    )
    reply = json.loads(pc(command, timeout=240))
    assert (
        reply["packet"] == expected["packet"]
        and reply["manifest"] == expected["config_sha256"]
    )
    dump(RECEIPT, dict(at=now(), code=commit(), source=sha(__file__), **reply))


def after_pair(decision, old, revised):
    if decision == "retain":
        path = old / "pair/verified.json"
    elif decision == "adopt":
        path = revised / "pair/verified.json"
        if (revised / "eligibility/verified.json").exists():
            assert not path.exists()
            path = revised / "eligibility/verified.json"
            proof = rd(path)
            assert proof["pair_run"] is False and proof["allowed_slots"] == 1
            assert proof["proof"] == sha(revised / "single.json")
            return path
    else:
        raise ValueError("unsigned input condition")
    if not path.is_file():
        return None
    check = rd(path)
    assert len(check["verified"]) == 2
    state = rd(path.parent / "status.json")
    assert state["phase"] == "complete" and check["decision"] == state["decision"]
    assert all(row["done"] for row in state["jobs"].values())
    assert all(
        sha(V / "out/review21" / key / "verified.json") == s
        for key, s in check["verified"].items()
    )
    return path


def completion(sealed, release, recorded_at):
    """Keep the Windows progress clock and the Oracle receipt clock distinct."""
    assert set(sealed) == {"at", "finished", "scored"}
    assert isinstance(sealed["finished"], dict) and len(sealed["finished"]) == 40
    assert sealed["scored"] == 0 and sealed["at"] > 0
    return dict(
        at=recorded_at,
        recorded_at=recorded_at,
        progress_at=sealed["at"],
        release=release,
        finished=sealed["finished"],
        scored=0,
    )


def remote_receipt(reply, release, recorded_at):
    progress, live = reply["progress"], reply["live"]
    assert live["stage"] == "sealed" and live["completed"] == 40 and live["scored"] == 0
    assert live["at"] >= progress["at"]
    return dict(completion(progress, release, recorded_at), sealed_at=live["at"])


def monitor():
    with (STAGE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not MARK.exists()
        pending = verify()
        assert rd(RECEIPT)["packet"] == pending["packet"]
        while True:
            if any((p / "STOP").exists() for p in (STAGE, V / "out/review28")):
                return
            if GLOBAL.exists():
                gate = after_pair(rd(GLOBAL)["decision"], V / "out/review25", CONT)
                if gate:
                    break
            time.sleep(15)
        request = dict(
            digest=pending["config_sha256"],
            after_pair=sha(gate),
            at=now(),
            code=commit(),
            source=sha(__file__),
        )
        with MARK.open("x") as f:
            json.dump(request, f)
        result = pc(
            "expected="
            + repr(pending)
            + "\nrequest="
            + repr(request)
            + "\n"
            + HEADER
            + CHECK
            + """
assert get(root/'prepared.json')==expected
with (root/'release.json').open('x') as f:json.dump(request,f)
with (root/'console.log').open('xb') as out:
 ans=subprocess.run([sys.executable,'-Bu',str(src/'sealedpc28.py'),'--start',request['digest']],cwd=root,stdout=out,stderr=subprocess.STDOUT)
assert ans.returncode==0 and get(root/'live.json')['stage']=='sealed'
print(json.dumps(dict(progress=get(root/'progress.json'),live=get(root/'live.json'))))
""",
            timeout=7 * 86400,
        )
        dump(
            STAGE / "completed.json",
            remote_receipt(json.loads(result), sha(MARK), now()),
        )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--stage"], ["--monitor"])
    if sys.argv[1] == "--stage":
        stage()
    else:
        try:
            monitor()
        except Exception:
            dump(
                STAGE / ("issue-" + str(time.time_ns()) + ".json"),
                dict(at=now(), trace=traceback.format_exc()),
            )
            raise
