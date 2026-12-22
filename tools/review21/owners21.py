"""Single Oracle owner ledger. All changes under the same advisory lock."""

import fcntl
from contextlib import contextmanager
from pathlib import Path
from context import V, rd, sha, dump, now, commit
from gate16 import R
from local16 import data, design, GROUP
from schedule19 import OUT as PRIOR, B

BASE = Path(__file__).parent.resolve()
O = V / "out/review21"
L = O / "ledger.json"
APP = O / "approved21.json"
PLAN = PRIOR / "manifest.json"
MODELS = ("transolver", "meshgraphnet")
ORDER = (
    "E01",
    "E03",
    "E07",
    "E04",
    "E05",
    "E06",
    "E10",
    "E02",
    "01",
    "02",
    "09",
    "E8",
    "E9",
)
HOLD = O / "retire.json"
FIXED = "969733def997b0dbe980d5315fde6d2a2899848d"
ALL = {s["id"]: s for n, (_, jobs) in rd(PLAN).items() for s in jobs}
MAP = {s["id"]: n for n, (_, jobs) in rd(PLAN).items() for s in jobs}


def ready():
    old = rd(HOLD)
    assert sha(PLAN) == old["original"] and len(ALL) == 100
    assert rd(PRIOR / "issue.json")["kind"] == "InterruptedError"
    assert (
        not (PRIOR / "handoff.json").exists()
        and sha(O / "prior-schedule.stop") == old["expected"]
    )
    assert not any(
        (d / "STOP").exists() for d in (O, R, PRIOR, B, R.parent / "review9")
    )
    assert not (O / "HALT").exists()
    assert not any((R / n / "attempt.json").exists() for n in rd(PLAN))
    assert rd(O / "release.json")["manifest"] == sha(APP)


def pending(s, ledger):
    return s["id"] not in ledger["claims"]


def remaining(name, ledger):
    return [s for s in rd(PLAN)[name][1] if pending(s, ledger)]


def next_pc(ledger):
    for m in MODELS:
        jobs = [s for s in ALL.values() if s["role"] == "main" and s["model"] == m]
        assert len(jobs) == 13
        waiting = sorted(
            [s for s in jobs if pending(s, ledger)], key=lambda s: ORDER.index(s["ex"])
        )
        if waiting:
            return waiting[0]
        if not all(ledger["claims"][s["id"]].get("verified") for s in jobs):
            return None
    return None


def claim(ledger, jobs, owner, name):
    if not jobs or len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("empty or duplicate")
    if owner == "pc":
        assert jobs == [next_pc(ledger)] and not any(
            r["owner"] == "pc" and not r.get("verified")
            for r in ledger["claims"].values()
        )
    else:
        assert owner == "kaggle" and jobs == remaining(name, ledger)
    for s in jobs:
        if s != ALL[s["id"]] or not pending(s, ledger):
            raise ValueError("not available")
    for s in jobs:
        ledger["claims"][s["id"]] = dict(owner=owner, session=name, at=now())
    refresh(ledger)


def refresh(ledger):
    ledger["remaining_for_kaggle"] = {
        n: [s["id"] for s in remaining(n, ledger)] for n in rd(PLAN)
    }
    ids = sum(ledger["remaining_for_kaggle"].values(), [])
    assert len(ids) == len(set(ids)) and not set(ids).intersection(ledger["claims"])
    assert set(ids).union(ledger["claims"]) == set(ALL)


@contextmanager
def locked():
    with (O / "owners.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        ready()
        q = rd(L)
        assert q["original"] == sha(PLAN) and q["release"] == sha(O / "release.json")
        before = rd(L)
        yield q
        if q != before:
            refresh(q)
            q["at"] = now()
            dump(L, q)


def prepare():
    from verify20 import all_results, POLICY
    from dispatch19 import check
    from plan16 import bundle
    from protocol7 import require_authorized
    from roster10 import P
    from dispatch10 import PROOF

    old = rd(HOLD)
    assert not (Path("/proc") / str(old["pid"])).exists()
    assert rd(PRIOR / "issue.json")["kind"] == "InterruptedError"
    marker = PRIOR / "STOP"
    if not (O / "prior-schedule.stop").exists():
        assert marker.stat().st_ino == old["ino"] and sha(marker) == old["expected"]
        marker.rename(O / "prior-schedule.stop")
    check()
    assert not L.exists()
    digest = POLICY["application_sha256"]
    assert digest == bundle()[0]
    import zipfile, hashlib

    olddata = V / "out/review20"
    sources = {"kaggle.zip": digest}
    for file in ("worker20.py", "stage20.py", "lazy20.py", "policy.json"):
        sources[file] = sha(BASE.parent / "review20" / file)
    sources["node21.py"] = sha(BASE / "node21.py")
    with zipfile.ZipFile(olddata / "kaggle.zip") as z:
        for n in z.namelist():
            sources["package/" + n] = hashlib.sha256(z.read(n)).hexdigest()
    peak = {
        r["model"]: r["rss"]
        for r in all_results()
        if r["compatible"] and r["model"] in MODELS
    }
    assert set(peak) == set(MODELS)
    jobs = {
        k: s for k, s in ALL.items() if s["model"] in MODELS and s["role"] == "main"
    }
    assert len(jobs) == 26
    for s in jobs.values():
        require_authorized(
            rd(P), s["model"], "main", kaggle=False, verified_stop=rd(PROOF)
        )
    examples = {}
    for e in ORDER:
        group = GROUP[e]
        pkg = V / "out/review9/bundle" if group == "pilots" else R / "datasets" / group
        receipt = rd(pkg / "receipt.json")
        root = data(e)
        assert receipt["manifest"] == sha(root / "ready.json")
        meta = rd(root / (e + ".json"))
        files = rd(root / "ready.json")
        selected = {
            key + ".pt": files[key + ".pt"] for key in [e, *meta["train"], *meta["val"]]
        }
        examples[e] = dict(
            group=group,
            train=meta["train"],
            val=meta["val"],
            geometry=design(e),
            files=selected,
            data=receipt["sha256"],
        )
    config = dict(
        commit=FIXED,
        launcher=commit(),
        files=sources,
        examples=examples,
        peak=peak,
        patience=rd(P)["patience"],
        jobs=jobs,
    )
    dump(APP, config)
    dump(
        O / "release.json",
        dict(at=now(), manifest=sha(APP), old=sha(PLAN), code=commit()),
    )
    q = dict(original=sha(PLAN), release=sha(O / "release.json"), claims={})
    refresh(q)
    ready()
    dump(L, q)
    print(peak, next_pc(q)["id"], sha(APP))


if __name__ == "__main__":
    prepare()
