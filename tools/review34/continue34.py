"""Start only from all six LR decisions. Preserve the E02 and FE gates in their existing paths."""

import time, traceback, sys
from context import dump, rd, sha, now, commit
from guard34 import D, PC, P, C, RULE, PIN, mutex
from freeze34 import ROOT, APP, PLAN, SIGN, RESULT, freeze, validated


def slots_for_pair(book):
    return set(book.get("model_hold", {})) & {"transolver", "meshgraphnet"}


def lookup_pair(book):
    # Follow both input- and LR-supersession links while keeping the actual
    # approved E02 IDs and requiring a closed E08 for each of the two models.
    from pair_policy25 import choose

    aliases = dict(book["jobs"])
    for name in ("prior34", "prior29"):
        for k, row in book[name].items():
            assert k not in aliases
            aliases[k] = aliases[row["successor"]]
    return choose(dict(book, jobs=aliases))


def signed():
    import resume29 as r

    r.forbid()
    assert sha(RULE) == PIN and not any((p / "STOP").exists() for p in [D, C, P, ROOT])
    assert not list(P.glob("issue-*.json")) and not list(D.glob("incident-*.json"))
    mark = rd(SIGN)
    assert mark["source"] == sha(C / "contract.json") and mark["selection"] == sha(
        RESULT
    )
    assert mark["policy"] == PIN and rd(r.single.LEDGER)["lr34"]["contract"] == sha(
        SIGN
    )
    assert mark["assets"] == rd(C / "contract.json")["assets"]
    for name, path in (
        ("application", APP),
        ("roster", PLAN),
        ("changes", ROOT / "changes.json"),
    ):
        assert sha(path) == mark[name]
    assert sha(ROOT / "station26.py") == mark["assets"]["station29.py"]
    return r.SAFE()


def configure():
    import resume29 as r

    assert r.PAIR == C / "pair"
    r.ROOT, r.PLAN, r.APP, r.SIGN = ROOT, PLAN, APP, SIGN
    r.signed = signed
    r.pair_specs = lookup_pair
    r.configure()
    assert r.ledger.PLAN == PLAN and r.ledger.safe is signed
    assert r.sequence.safe is signed and r.twin.choose is lookup_pair
    assert (
        r.twin.PAIR == C / "pair" and r.twin.NEW == r.single.NEW == r.ledger.NEW == APP
    )
    return r


def pair_or_skip(r):
    gate = rd(PC / "owners.json")
    assert not (C / "single.json").exists() and not r.PAIR.exists()
    blocked = slots_for_pair(gate)
    signed()
    if blocked:
        # One slot, without fabricating a successful two-job trial.
        dump(ROOT / "single.json", dict(at=now(), slots=1, reason=sorted(blocked)))
        assert r.pair_slots() == 1
        assert not (C / "eligibility").exists()
        (C / "single.json").write_bytes((ROOT / "single.json").read_bytes())
        dump(C / "eligibility/verified.json", rd(ROOT / "eligibility/verified.json"))
    else:
        lookup_pair(gate)
        r.twin.main()
        assert r.pair_slots() in (1, 2)
        with r.single.locked() as q:
            for k in r.pair_policy25.IDS:
                j = q["jobs"][k]
                reason = r.anomaly(q["jobs"], k, j["score"])
                if reason:
                    j.update(stage="investigate", reason=reason)
                    q.setdefault("model_hold", {})[j["spec"]["model"]] = dict(
                        id=k, at=now(), reason=reason
                    )


def wait_for_fe(r):
    # The existing release28 monitor owns the only dispatch. This queue reads
    # its completion marker, never the reference arrays of the unseen designs.
    from release28 import after_pair, MARK, STAGE
    from transition30 import receipt, DONE

    gate = after_pair("adopt", PC, C)
    assert gate and gate.is_file()
    dump(ROOT / "fe-wait.json", dict(at=now(), gate=sha(gate)))
    while not DONE.exists():
        if (
            (STAGE / "STOP").exists()
            or list(STAGE.glob("issue-*.json"))
            or (D / "STOP").exists()
        ):
            raise RuntimeError("FE paused or requires reconciliation")
        r.forbid()
        time.sleep(10)
    receipt(rd(MARK), gate, rd(DONE))
    dump(ROOT / "fe-closed.json", dict(at=now(), proof=sha(DONE), scored=0))


def continue_roster(r):
    signed()
    r.ledger.initialize()
    while True:
        wave = r.ledger.claim()
        if not wave:
            r.sequence.log("drained", held=rd(r.single.LEDGER)["held"])
            return
        terminal = r.sequence.monitor(wave)
        status = r.sequence.finalize(wave, terminal)
        if status["failure"]["block"]:
            raise RuntimeError(status["failure"]["cause"])


def start():
    import resume29 as base

    while (
        not (D / "complete.json").exists()
        or rd(base.single.LEDGER).get("lr34", {}).get("stage") != "validated"
    ):
        if any((D / n).exists() for n in ["STOP", "handoff-incident.json"]) or list(
            D.glob("incident-*.json")
        ):
            raise RuntimeError("comparison needs review")
        time.sleep(3)
    lock = base.single.O / "pc-single.lock"
    with mutex(P / "resume.lock"), mutex(ROOT.parent / "main.lock"):
        with mutex(lock, True):
            assert (
                not ROOT.exists()
                and not base.PAIR.exists()
                and not (C / "single.json").exists()
            )
            assert not (C / "STOP").exists()
            freeze()
            r = configure()
            r.ledger.arm()
            signed()
            r.main_e08()
        pair_or_skip(r)
        with mutex(lock, True), mutex(ROOT / "oracle.lock"):
            wait_for_fe(r)
            continue_roster(r)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--after-validation"]
    with mutex(D / "successor.lock"):
        try:
            start()
        except Exception:
            dump(
                D / ("main-incident-" + str(time.time_ns()) + ".json"),
                dict(at=now(), code=commit(), trace=traceback.format_exc()),
            )
            raise
