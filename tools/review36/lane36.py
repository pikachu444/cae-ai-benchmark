"""Adoption only. One RMS job between successive completed non-Geo jobs.

Use the existing station, profile, restart, memory and validation implementation
in an isolated namespace. The main admission lock spans the device lease.
"""

import importlib.util
import time, sys, traceback
from contextlib import contextmanager
from guard34 import mutex
from context import sha, rd, now, dump, V
from revision36 import (
    MAIN,
    ROOT,
    PC,
    D,
    UNITS,
    CONTRACT,
    BOOK,
    MAP,
    SUB,
    CURRENT,
    APPLICATION,
    SIGN,
    EXAMPLES,
    GEO,
    PIN,
    configure,
    signed,
    metadata,
    project,
    validate,
    enable,
)


def clone(name):
    path = V / "tools/review26" / (name + ".py")
    spec = importlib.util.spec_from_file_location("rms36_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def select(q, jobs, held, slots):
    assert slots == 1
    if GEO in held:
        return None, []
    for ex in EXAMPLES:
        (k,) = [k for k, v in jobs.items() if v["spec"]["ex"] == ex]
        stage = jobs[k]["stage"]
        if stage == "verified":
            continue
        if stage == "reserved":
            return "measure", [k]
        if stage in ("profiled", "parked"):
            return "continue", [k]
        raise ValueError((k, stage))
    return None, []


def subset(book, plan):
    jobs = book["jobs"]
    assert len(jobs) == 15 and set(jobs) == set(rd(MAP).values())
    for k, v in jobs.items():
        assert v["owner"] == "pc" and v["spec"] == plan[k] and v["spec"]["model"] == GEO
        assert k.startswith("rms36-") and v["spec"]["id"] == k
    return jobs


@contextmanager
def own():
    with mutex(MAIN / "lock"):
        q = rd(SUB)
        yield q
        subset(q, rd(CURRENT))
        dump(SUB, q)


def guard():
    proof = rd(CONTRACT)
    assert proof["rule"] == PIN and signed()["operator_stop"]
    assert not any((d / "STOP").exists() for d in (D, MAIN, ROOT))
    assert proof["source"] == sha(SIGN) and proof["driver"] == sha(__file__)
    assert (
        proof["decision"] == sha(D / "decision.json")
        and rd(D / "decision.json")["decision"] == "adopt"
    )
    assert proof["units"] == sha(UNITS) and proof["links"] == sha(MAP)
    assert proof["roster"] == sha(CURRENT) and proof["application"] == sha(APPLICATION)
    assert proof["original"] == sha(MAIN / "original.json")
    for filename, h in proof["assets"].items():
        assert sha(MAIN / filename) == h
    assert sha(MAIN / "station26.py") == proof["assets"]["station36.py"]
    assert rd(MAIN / "installed.json")["files"] == {
        **rd(ROOT / "installed.json")["files"],
        **proof["assets"],
    }
    q = rd(BOOK)
    assert q["revision36"]["contract"] == sha(CONTRACT)
    assert q["model_hold"][GEO]["reason"] == "superseded_by_rms36"
    assert {k: q["jobs"][k] for k in rd(MAP)} == rd(MAIN / "original.json")
    assert q["continuous26"]["slots"] == 1 and not q["continuous26"]["failure"]["block"]
    validate(project(q, rd(MAP), rd(SUB)), rd(CURRENT))
    assert not rd(SUB)["continuous26"]["failure"]["block"]


def isolated(r):
    ledger = clone("ledger26")
    worker = clone("continuous26")
    for module in (ledger, worker):
        module.ROOT = MAIN
        module.WAVES = MAIN / "waves"
        module.CLAIMS = MAIN / "claims"
        module.LEDGER = SUB
        module.safe = guard
        module.locked = own
    ledger.NEW = APPLICATION
    ledger.HERE = MAIN
    ledger.PLAN = CURRENT
    ledger.cases = metadata
    ledger.validate = subset
    ledger.held_now = lambda q, jobs, bound: set(q["model_hold"])
    ledger.next_work = select
    worker.CURRENT = MAIN / "current.json"
    worker.ENTRY = r.sequence.ENTRY.replace("station29.py", "station36.py")
    assert "station36.py" in worker.ENTRY
    for name in ("files", "check_wave", "wave_path", "rescore", "close_wave", "claim"):
        setattr(worker, name, getattr(ledger, name))
    return ledger, worker


def ready(q, live):
    lane = q["continuous26"]
    assert not lane["failure"]["block"] and lane["slots"] == 1
    if not lane["wave"]:
        return (
            "idle"
            if not any(
                j["stage"] in ("measuring", "training") for j in q["jobs"].values()
            )
            else None
        )
    if (
        lane["wave"] != live["wave"]
        or not live.get("known")
        or live.get("active")
        or not live.get("terminal")
    ):
        return None
    (k,) = live["states"]
    row = q["jobs"][k]
    if row["stage"] != "training" or "remote_holds" not in row:
        return None
    assert row["run_id"] == live["states"][k]["job"]["run_id"]
    if live["terminal"]["results"][k]["stage"] == "complete":
        return k
    return None


def ahead(r, check=guard):
    """Wait for a successful handover. Do not take an unverified or active slot."""
    while True:
        q = rd(BOOK)
        live = rd(ROOT / "current.json")
        owner = ready(q, live)
        if owner:
            with mutex(PC / "lock", True):
                q = rd(BOOK)
                live = rd(ROOT / "current.json")
                if owner != ready(q, live):
                    continue
                check()
                if owner != "idle":
                    start = time.monotonic()
                    claim = ROOT / "claims" / owner
                    while not (claim / "result.json").exists():
                        if (claim / "verification-error.json").exists():
                            raise RuntimeError("preceding score")
                        assert time.monotonic() - start < 180
                        time.sleep(0.5)
                    assert rd(claim / "result.json")["verified"] == sha(
                        V / "out/review21" / owner / "verified.json"
                    )
                snap = r.sequence.inspect(live["wave"])
                assert snap["known"] and not snap["active"] and snap["terminal"]
                yield owner, live["wave"]
                return
        if (MAIN / "STOP").exists() or (D / "STOP").exists():
            raise InterruptedError
        time.sleep(0.25 if live.get("terminal") else 2)


def one(ledger, worker, owner, wave):
    """Use the already-held device lease for one main, including its profile."""
    guard()
    dump(
        MAIN / "lease.json",
        dict(at=now(), previous=owner, wave=wave, contract=sha(CONTRACT)),
    )
    while True:
        digest = ledger.claim()
        assert digest
        packet = ledger.check_wave(digest)
        (k,) = packet["claims"]
        terminal = worker.monitor(digest)
        result = worker.finalize(digest, terminal)
        assert not result["failure"]["block"]
        v = rd(SUB)["jobs"][k]
        if v["stage"] == "profiled":
            continue
        print(now(), k, v["stage"], flush=True)
        assert v["stage"] in ("verified", "investigate")
        break
    dump(
        MAIN / "returned.json",
        dict(at=now(), lease=sha(MAIN / "lease.json"), completed=k),
    )
    return k


def dispatch():
    enable()
    r = configure()
    ledger, worker = isolated(r)
    while True:
        guard()
        q = rd(SUB)
        if q["model_hold"] or all(v["stage"] == "verified" for v in q["jobs"].values()):
            break
        with contextmanager(ahead)(r) as (owner, wave):
            one(ledger, worker, owner, wave)
        time.sleep(3)
    dump(MAIN / "closure.json", dict(at=now(), proof=sha(SUB), held=q["model_hold"]))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--adopt"]
    with mutex(D / "revision.lock"):
        try:
            dispatch()
        except Exception:
            dump(
                D / ("revision-issue-" + str(time.time_ns()) + ".json"),
                dict(at=now(), trace=traceback.format_exc()),
            )
            raise
