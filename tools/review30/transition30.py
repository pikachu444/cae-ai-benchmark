"""One notebook handoff. No secondary submission for the 48, E08, pair, or FE.

Only the pre-existing series can change the pilot ownership. The PC lock is
queued *during* the E02 experiment to separate the subsequent 200-step speed
measurements from the reserved OpenCourant interval. When E02 is skipped,
the loaded controller awaits pair/verified.json forever. Never manufacture
that file. Use the authorized eligibility gate and the original claim code.
"""

import fcntl
import itertools
import sys
import time
import traceback
from context import V, sha, now, rd, dump, commit
import resume29 as r
from release28 import STAGE, MARK, after_pair
from install26 import cases
from selection29 import MODELS
from policy26 import held_models

D = V / "out/review30"
SINGLE = r.ROOT / "single.json"
DONE = STAGE / "completed.json"


def audit():
    r.forbid()
    r.ledger.confirm()
    book = rd(r.single.LEDGER)
    plan = rd(r.ROSTER)
    assert sha(r.ROSTER) == rd(r.OLD / "armed.json")["roster"]
    problems = list(r.P.glob("issue-*.json"))
    assert (
        len(problems) == 1
        and sha(problems[0]) == rd(r.D / "lineage.json")["evidence"]["previous_exit"]
    )
    assert rd(problems[0])["trace"].strip().endswith("AssertionError")
    key = rd(r.D / "handoff.json")["next"]
    job = book["jobs"][key]
    assert (
        job["stage"] == "wait_global29"
        and not job.get("session")
        and job["owner"] == "pc"
    )
    assert not any((p / key).exists() for p in (r.single.O, r.single.OUT))
    profile = r.profiles()
    app = rd(r.BASE)
    examples = dict(app["examples"])
    examples["E09"] = cases("E09")
    from local16 import data

    root = data("E08")
    examples["E08"] = dict(rd(root / "E08.json"), files=rd(root / "ready.json"))
    summary = rd(r.single.OUT / "summary.json")
    results = []
    for bits in itertools.product(["adopt", "retain"], repeat=len(MODELS)):
        choices = dict(zip(MODELS, bits, strict=True), geotransolver="adopt")
        q, roster = r.revision(book, plan, choices)
        method = r.link(q, roster, summary, profile)["selection29"]
        for k, s in roster.items():
            assert bool(r.active(s, method, examples[s["ex"]])) == (
                k in method["scaled"]
            )
            if s["ex"] == "E08" and q["jobs"][k]["stage"] == "fit":
                # Synthetic gate state only, never persisted or scored.
                q["jobs"][k].update(stage="verified", score=dict(case_pct=10))
        assert not held_models(q["jobs"], 20.883253926883395)
        assert tuple(x["id"] for x in r.pair_specs(q)) == r.pair_policy25.IDS
        assert all(q["jobs"][k] == book["jobs"][k] for k in book["secondary28"]["ids"])
        results.append(len(q["prior29"]))
    assert book == rd(r.single.LEDGER)
    return dict(
        at=now(),
        source=sha(__file__),
        code=commit(),
        cases=len(results),
        roster=sha(r.ROSTER),
        roles=len(plan),
        minimum=min(results),
        maximum=max(results),
        next=key,
        station={k: len(v) for k, v in r.source().items()},
        prior_exit=sha(problems[0]),
    )


def branch(single, paired, blockers):
    if single is not None:
        if (
            paired
            or single["slots"] != 1
            or set(single["reason"]) != blockers
            or not blockers
        ):
            raise ValueError("conflicting E02 disposition")
        return "solo"
    if paired:
        return "pair"
    return "pending"


def disposition():
    q = rd(r.single.LEDGER)
    return branch(
        rd(SINGLE) if SINGLE.is_file() else None,
        r.PAIR.exists(),
        set(q.get("model_hold", {})) & {"transolver", "meshgraphnet"},
    )


def receipt(marker, gate, done):
    assert marker["after_pair"] == sha(gate)
    assert (
        done["release"] == sha(MARK)
        and done["scored"] == 0
        and len(done["finished"]) == 40
    )


def checked():
    if (D / "STOP").exists() or (STAGE / "STOP").exists():
        raise InterruptedError("stop")
    r.forbid()
    if list(r.D.glob("issue-*.json")) or list(STAGE.glob("issue-*.json")):
        raise RuntimeError("review signed state before further claims")


def event(action, **kw):
    dump(
        D / "transition.json",
        dict(at=now(), action=action, code=commit(), source=sha(__file__), **kw),
    )
    print(now(), action, flush=True)


def remaining():
    """Called only if no E02 jobs were issued and the original waiter cannot advance."""
    assert disposition() == "solo" and not r.PAIR.exists()
    assert "continuous26" not in rd(r.single.LEDGER)
    assert r.pair_slots() == 1
    r.signed()
    r.ledger.initialize()
    event("single_slot_after_skipped_pair", proof=sha(SINGLE))
    while True:
        checked()
        assert not r.PAIR.exists()
        digest = r.ledger.claim()
        if not digest:
            event("drained")
            return
        wave = r.ledger.check_wave(digest)
        assert wave["slots"] == len(wave["claims"]) == 1
        terminal = r.sequence.monitor(digest)
        status = r.sequence.finalize(digest, terminal)
        if status["failure"]["block"]:
            raise RuntimeError(status["failure"]["cause"])


def bridge():
    event("waiting_for_e08_gate")
    while not (r.ROOT / "e08.json").is_file() or disposition() == "pending":
        checked()
        time.sleep(8)
    checked()
    route = disposition()
    assert not (r.PAIR / "verified.json").exists()
    r.configure()
    r.signed()
    # Under a real pair, pair25 already owns the lock until both signed scores exist.
    # When the pair is skipped, the old process only watches the missing pair path.
    event("queued_for_pc_lock", mode=route)
    with (r.single.O / "pc-single.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        checked()
        assert disposition() == route and "continuous26" not in rd(r.single.LEDGER)
        assert r.signed()["operator_stop"]
        if route == "solo":
            assert r.pair_slots() == 1
        gate = after_pair("adopt", r.single.OUT, r.ROOT)
        assert gate and gate.is_file()
        event("reserved_for_impact", gate=sha(gate), mode=route)
        while not DONE.exists():
            checked()
            time.sleep(10)
        receipt(rd(MARK), gate, rd(DONE))
        event("sealed_40", proof=sha(DONE), mode=route)
        if route == "solo":
            remaining()
        # On normal completion only the original resume29 acquires the lock next.


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--audit"]:
        result = audit()
        dump(D / "preflight.json", result)
        print(result)
    elif sys.argv[1:] == ["--bridge"]:
        with (D / "transition.lock").open("a") as mutex:
            fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert rd(D / "preflight.json")["source"] == sha(__file__)
            assert not (D / "transition.json").exists()
            try:
                bridge()
            except Exception:
                event("blocked", trace=traceback.format_exc())
                raise
    else:
        raise ValueError("operation")
