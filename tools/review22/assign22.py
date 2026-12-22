"""Disjoint PC lane and two-slot Kaggle lane. Existing reservations have priority."""

from pathlib import Path
import uuid
from context import rd, dump, sha, now, commit, V
from owners21 import L, ALL, R, APP, ORDER, PLAN, refresh, locked, remaining, FIXED
from schedule19 import PREVIOUS

BASE = Path(__file__).resolve().parent
Y = V / "out/review22"
NEW = Y / "approved22.json"
MODELS = ("transolver", "meshgraphnet", "lite-5M")
HEAVY = {"geotransolver", "figconvunet", "meshgraphnet_ar", "lite-29M"}
FIRST = "r16-p1_dynamic-transolver-E01-s41"
WANTED = [
    j["id"]
    for j in sorted(
        [s for s in ALL.values() if s["role"] == "main" and s["model"] in MODELS],
        key=lambda s: (MODELS.index(s["model"]), ORDER.index(s["ex"])),
    )
]
assert len(WANTED) == len(set(WANTED)) == 39 and WANTED[0] == FIRST


def pending_claim():
    return dict(owner="pc-reserved", at=now(), session=None)


def prioritize(ledger):
    # pc-reserved has no start right. A single item can be promoted to pc.
    for k in WANTED:
        if k not in ledger["claims"]:
            ledger["claims"][k] = pending_claim()
    refresh(ledger)
    for n in rd(PLAN):
        for s in remaining(n, ledger):
            assert s["model"] in HEAVY


def active(q):
    live = [
        k
        for k, r in q["claims"].items()
        if r["owner"] == "pc" and not r.get("verified")
    ]
    assert len(live) <= 1
    return live[0] if live else None


def candidate(q):
    if active(q):
        return None
    for k in WANTED:
        row = q["claims"][k]
        if row["owner"] == "pc-reserved":
            return k
        if not row.get("verified"):
            return None
    return None


def promote(q, key, free, peak):
    assert key in WANTED and key == candidate(q)
    if free - peak < 500_000_000:
        return None
    session = str(uuid.uuid4())
    q["claims"][key].update(owner="pc", at=now(), session=session, available=free)
    return session


def prepare():
    from verify20 import all_results
    from protocol7 import require_authorized
    from roster10 import P
    from dispatch10 import PROOF
    from plan16 import bundle

    assert not NEW.exists()
    p = rd(APP)
    assert p["commit"] == FIXED and p["files"]["kaggle.zip"] == bundle()[0]
    peaks = {s["model"]: s["rss"] for s in all_results() if s["compatible"]}
    assert set(peaks) == set(MODELS)
    for key in WANTED:
        spec = ALL[key]
        require_authorized(
            rd(P), spec["model"], "main", kaggle=False, verified_stop=rd(PROOF)
        )
        assert (spec["seed"], spec["batch"], spec["updates"]) == (41, 1, 8000)
    for f in ("node22.py", "io22.py"):
        p["files"][f] = sha(BASE / f)
    # The E01 recovery authenticates against its original manifest. Its ID cannot launch again.
    p.update(
        peak=peaks, launcher=commit(), jobs={k: ALL[k] for k in WANTED if k != FIRST}
    )
    dump(NEW, p)
    print(sha(NEW), peaks)


def reserve():
    assert NEW.exists() and not (Y / "split.json").exists()
    previous = {
        s["id"]
        for n in PREVIOUS
        for s in sum(rd(R / n / "run.json")["config"]["plan"]["slots"], [])
    }
    assert len(previous) == 8 and not previous.intersection(WANTED)
    with locked() as ledger:
        assert set(ledger["claims"]) == {FIRST} and active(ledger) == FIRST
        assert (
            ledger["claims"][FIRST]["session"]
            == rd(Y / "recover22.json")["job"]["session"]
        )
        dump(Y / "prior.json", ledger)
        prioritize(ledger)
        heavy = [s for n in rd(PLAN) for s in remaining(n, ledger)]
        assert len(heavy) == 61 and sum(s["role"] == "main" for s in heavy) == 55
        dump(
            Y / "split.json",
            dict(
                at=now(),
                commit=commit(),
                manifest=sha(NEW),
                ledger_prior=sha(L),
                pc=WANTED,
                protected=sorted(previous),
                kaggle=[s["id"] for s in heavy],
            ),
        )
