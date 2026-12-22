"""Recover a sealed receipt and rejoin the existing single-slot roster, without any FE launch path."""

import hashlib
import json
import os
import sys
from context import dump, rd, sha, now, commit, V
from continue34 import (
    configure,
    signed,
    continue_roster,
    mutex,
    C,
    D,
    P,
    PC,
    ROOT,
    PLAN,
    SIGN,
)
from release28 import completion, MARK, STAGE, after_pair, verify
from seal35 import OUT
from transition30 import DONE, receipt

ARCHIVE = OUT / "archive"
RECORD = ARCHIVE / "resolution.json"


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def validate_proof(p, release):
    assert p["stage"] == "sealed" and p["release_sha"] == release
    assert p["checks"] == dict(
        outputs=120, normal=40, volume=40, timestep=40, energy=40
    )
    assert p["progress"]["at"] <= p["live_at"]
    return dict(
        completion(p["progress"], release, "pending"),
        sealed_at=p["live_at"],
        progress_sha256=p["progress_sha"],
        live_sha256=p["live_sha"],
    )


def persist(path, expected):
    if not path.exists():
        dump(path, expected)
    assert rd(path) == expected


def archive(archive_dir, paths):
    archive_dir.mkdir(exist_ok=True)
    for p, digest in paths.items():
        target = archive_dir / p.name
        if p.exists():
            assert not target.exists() and sha(p) == digest
            os.rename(p, target)
        assert sha(target) == digest and not p.exists()


def originals(r, gate):
    q = rd(PC / "owners.json")
    jobs = r.ledger.validate(q, rd(PLAN))
    keys = set(rd(gate)["verified"]) | {
        a["spec"]["id"] for a in rd(ROOT / "e08.json")["jobs"].values()
    }
    assert len(keys) == 9 and r.pair_slots() == 1
    if "continuous26" not in q:
        assert {k for k, j in jobs.items() if j["stage"] == "verified"} == keys
        assert all(
            j["stage"] in ("verified", "reserved", "queued") for j in jobs.values()
        )
    else:
        assert q["continuous26"]["slots"] == 1 and q["continuous26"]["pair"] == sha(
            gate
        )
        assert not q["continuous26"]["failure"]["block"]
    for k in keys:
        a = jobs[k]
        assert a["owner"] == "pc" and a["stage"] == "verified"
        assert a["score"]["verified"] == sha(r.single.O / k / "verified.json")
    return {k: fingerprint(jobs[k]) for k in keys}


def reconcile(r):
    assert signed()["operator_stop"] and not (STAGE / "STOP").exists()
    gate = after_pair("adopt", PC, C)
    assert sha(gate) == rd(ROOT / "fe-wait.json")["gate"] == rd(MARK)["after_pair"]
    assert verify()["config_sha256"] == rd(MARK)["digest"]
    proof = rd(OUT / "remote.json")
    assert proof["source"] == sha(OUT.parents[1] / "tools/review35/seal35.py")
    expected = validate_proof(proof["evidence"], sha(MARK))
    assert set(expected["finished"]) == {
        v["key"] for v in rd(STAGE / "manifest.json")["jobs"]
    }
    closed = originals(r, gate)
    issues = list(STAGE.glob("issue-*.json")) + list(D.glob("main-incident-*.json"))
    if not RECORD.exists():
        assert not DONE.exists() and len(issues) == 2
        fe, main = issues
        assert "in monitor" in rd(fe)["trace"] and rd(fe)["trace"].strip().endswith(
            "TypeError: dict() got multiple values for keyword argument 'at'"
        )
        assert "in wait_for_fe" in rd(main)["trace"] and rd(main)[
            "trace"
        ].strip().endswith("RuntimeError: FE paused or requires reconciliation")
        dump(
            RECORD,
            dict(
                at=now(),
                cause="progress.at collided with local at",
                resolution="validated sealed progress; record both clocks, resume after FE",
                code=commit(),
                source=sha(__file__),
                release=sha(MARK),
                audit=sha(OUT / "remote.json"),
                contract=sha(SIGN),
                jobs=closed,
                issues={str(p.relative_to(V.parents[1])): sha(p) for p in issues},
            ),
        )
    entry = rd(RECORD)
    assert entry["contract"] == sha(SIGN) and entry["release"] == sha(MARK)
    assert entry["audit"] == sha(OUT / "remote.json") and entry["jobs"] == closed
    paths = {V.parents[1] / k: h for k, h in entry["issues"].items()}
    assert set(issues) <= set(paths)
    expected.update(at=entry["at"], recorded_at=entry["at"], audit=entry["audit"])
    persist(DONE, expected)
    receipt(rd(MARK), gate, rd(DONE))
    archive(ARCHIVE, paths)
    persist(ROOT / "fe-closed.json", dict(at=entry["at"], proof=sha(DONE), scored=0))
    assert originals(r, gate) == closed
    print(now(), "reconciled 40 sealed, 9 unchanged, slots=1", flush=True)


def resume():
    with (
        mutex(D / "successor.lock"),
        mutex(P / "resume.lock"),
        mutex(D / "main.lock"),
        mutex(V / "out/review21/pc-single.lock"),
        mutex(ROOT / "oracle.lock"),
    ):
        r = configure()
        assert r.single.O == V / "out/review21"
        with mutex(STAGE / "lock"):
            reconcile(r)
        continue_roster(r)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--resume"]
    try:
        resume()
    except BlockingIOError:
        print("Existing owner holds the lock. No new dispatch.")
