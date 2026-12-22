"""One read-only listener on the existing CPU ledger. No queue or laptop actions."""

import subprocess, sys, time, fcntl
from context import V, rd, sha, dump, now, commit
from guard34 import D, PC

ROOT = V / "out/review35"
SUMMARY = ROOT / "summary"
CONTRACT = D / "continuation"
TABLE = V / "tools/review35/table35.py"
STATUS = V / "out/status00-!000000000000000035e02.md"


def ready(jobs, plan):
    expected = [k for k, s in plan.items() if s["ex"] == "E02"]
    assert len(expected) == 7
    ok = {}
    for k in expected:
        j = jobs[k]
        assert j["spec"] == plan[k]
        if j["stage"] in ("verified", "investigate") and j.get("score"):
            check = V / "out/review21" / k / "verified.json"
            assert j["score"]["verified"] == sha(check)
            ok[k] = sha(check)
    return ok


def step():
    gate = rd(CONTRACT / "contract.json")
    assert gate["roster"] == sha(CONTRACT / "roster.json")
    seen = ready(rd(PC / "owners.json")["jobs"], rd(CONTRACT / "roster.json"))
    cur = SUMMARY / "current.json"
    prior = {}
    if cur.exists():
        prev = rd(cur)
        prior = rd(SUMMARY / prev["key"] / "run.json")["config"]["active"]
    assert prior.items() <= seen.items()
    if seen != prior:
        subprocess.run(
            [sys.executable, "-Bu", "-Wignore", str(TABLE), "--refresh"], check=True
        )
    proof = rd(cur)
    path = SUMMARY / proof["key"] / "validation.md"
    assert sha(path) == proof["files"]["validation.md"]
    if not STATUS.exists() or sha(STATUS) != sha(path):
        tmp = STATUS.with_suffix(".next")
        tmp.write_bytes(path.read_bytes())
        tmp.replace(STATUS)
        dump(
            SUMMARY / "published.json",
            dict(at=now(), models=proof["models"], table=sha(path), code=commit()),
        )
    return proof["models"]


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--watch"]
    with (ROOT / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (ROOT / "STOP").exists():
            if step() == 7:
                break
            time.sleep(90)
