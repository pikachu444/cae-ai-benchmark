"""One-shot, conditional main continuation. No changes to active laptop or Kaggle processes.

The original controller waits for review25/pair/verified.json. The new controller has its
own pair gate and roster. They are mutually exclusive and use the same machine locks.
"""

import fcntl
import sys
import time
import traceback
from pathlib import Path

from context import sha, rd, dump, commit, now
import continuous26 as sequence
import ledger26 as ledger
import lane25 as single
import pair25 as twin
import pair_policy25
from assign28 import ROSTER
from routing26 import validate, anomaly
from adapters29 import source
from global29 import D, P, RULE, verified
from selection29 import revision, profiles, final_decisions, GEO
from method29 import active

OLD = ROSTER.parent
ROOT = D / "continuation"
PAIR = ROOT / "pair"
PLAN = ROOT / "roster.json"
APP = ROOT / "application.json"
SIGN = ROOT / "contract.json"
BASE = single.NEW
OLDFILES = single.OUT / "pair"
ENTRY = sequence.ENTRY.replace("station26.py", "station29.py")
SEND = single.send
SAFE = ledger.safe
PAIR_CHECK = ledger.verified_pair
ORDER = (
    GEO,
    "transolver",
    "meshgraphnet",
    "lite-5M",
    "lite-29M",
    "figconvunet",
    "meshgraphnet_ar",
)


def forbid():
    if any(
        (p / "STOP").exists()
        for p in [P, D, OLD, ROOT, single.O, single.OUT, single.R, single.Q]
    ):
        raise RuntimeError("STOP")
    assert not OLDFILES.exists(), "The original pair gate is already active"


def sync(files):
    """Only transfer absent, versioned files. Refuse a different existing file."""
    refs = {p.name: p for p in files}
    assert len(refs) == len(files) and all(p.is_file() for p in files)
    names = sorted(refs)
    assert all(
        Path(n).name == n
        and n.replace("-", "").replace(".", "").replace("_", "").isalnum()
        for n in names
    )
    code = (
        "import hashlib,json,pathlib;print(json.dumps({n:hashlib.sha256(pathlib.Path(n).read_bytes()).hexdigest() for n in "
        + repr(names)
        + " if pathlib.Path(n).is_file()}))"
    )

    def readback():
        return sequence.command(sequence.REMOTE + ' -B -c "' + code + '"')

    hashes = {n: sha(p) for n, p in refs.items()}
    seen = readback()
    assert all(hashes[n] == h for n, h in seen.items())
    missing = [p for n, p in refs.items() if n not in seen]
    if missing:
        SEND(missing)
        assert readback() == hashes
    return hashes


def link(book, roster, reference, summaries):
    """Bind every new claim to the decision and check the roster before any ownership change."""
    choices = book["scale29"]["decisions"]
    method = dict(
        decisions=choices,
        scaled=book["scale29"]["scaled"],
        jobs=roster,
        profiles=summaries,
    )
    new = rd(BASE)
    for name in ORDER:
        amount = reference["probes"].get(name, {}).get("peak") or new["peak"][name]
        assert amount > 0
        new["peak"][name] = amount
    for k, s in roster.items():
        assert s["id"] == k and s == book["jobs"][k]["spec"]
        if s["ex"] in summaries:
            p = summaries[s["ex"]]
            assert p["train_ids"] and p["train_digest"]
        if s["ex"] == "E08" and book["jobs"][k]["stage"] == "fit":
            j = book["jobs"][k]
            j.setdefault("cost", dict(peak=new["peak"][s["model"]]))
            assert j["owner"] == "pc" and not j.get("session") and not j.get("score")
        if k in method["scaled"]:
            assert book["jobs"][k]["owner"] == "pc"
    new.update(selection29=method, jobs=roster)
    return new


def freeze():
    forbid()
    assert not ROOT.exists()
    assert sha(ROSTER) == rd(OLD / "armed.json")["roster"]
    decisions = final_decisions()
    assert decisions[GEO] == "adopt" and not list(D.glob("issue-*.json"))
    assert rd(D / "handoff.json")["target"] == "wait_global29"
    # No actor may have launched AR or E02. Check the exact expected exit, not just the presence of an issue file.
    issues = list(P.glob("issue-*.json"))
    assert len(issues) == 1 and '== "after_geo27"' in rd(issues[0])["trace"]
    ar = single.JOBS["meshgraphnet_ar"]["id"]
    assert not (single.O / ar).exists() and not (single.OUT / ar).exists()
    summary = rd(single.OUT / "summary.json")
    calibration = profiles()
    ROOT.mkdir()
    for n, text in source().items():
        (ROOT / n).write_text(text)
    paths = [ROOT / n for n in source()] + [D / "injection29.py"]
    hashes = sync(paths)
    for name in ("installed.json", "e09-handoff.json"):
        (ROOT / name).write_bytes((OLD / name).read_bytes())
    # ledger26 binds the station digest to this local file. The remote script has a distinct name.
    (ROOT / "station26.py").write_bytes((ROOT / "station29.py").read_bytes())
    forbid()
    with single.locked() as q:
        newer, roster = revision(q, rd(ROSTER), decisions)
        app = link(newer, roster, summary, calibration)
        app["files"].update(hashes)
        method = app["selection29"]
        method.update(
            code=commit(),
            criteria=sha(RULE),
            pilot=sha(D / "complete.json"),
            geometry=sha(P / "decision.json"),
        )
        for s in roster.values():
            if s["ex"] in app["examples"]:
                active(s, method, app["examples"][s["ex"]])
        for old, a in newer["prior29"].items():
            k = a["successor"]
            assert not (single.OUT / k).exists() and not (single.O / k).exists()
        dump(PLAN, roster)
        dump(APP, app)
        dump(ROOT / "previous.json", q)
        dump(
            SIGN,
            dict(
                at=now(),
                code=commit(),
                application=sha(APP),
                roster=sha(PLAN),
                previous=sha(ROOT / "previous.json"),
                approved=sha(ROSTER),
                assets=hashes,
                old_exit=sha(issues[0]),
                old_roster_unchanged=True,
            ),
        )
        newer["scale29"]["contract"] = sha(SIGN)
        q.update(newer)
    print(
        now(),
        "New main ledger",
        decisions,
        "prior count",
        len(newer["prior29"]),
        flush=True,
    )


def signed():
    forbid()
    agreement = rd(SIGN)
    assert agreement["application"] == sha(APP) and agreement["roster"] == sha(PLAN)
    assert agreement["approved"] == sha(ROSTER)
    assert sha(ROOT / "station26.py") == agreement["assets"]["station29.py"]
    assert rd(single.LEDGER)["scale29"]["contract"] == sha(SIGN)
    return SAFE()


def pair_specs(book):
    # The 25th-round safety rule still identifies E08 by the original id.
    aliases = dict(book["jobs"])
    for old, r in book["prior29"].items():
        assert old not in aliases
        aliases[old] = aliases[r["successor"]]
    return pair_policy25.choose(dict(book, jobs=aliases))


def pair_slots():
    if (ROOT / "single.json").exists():
        assert not PAIR.exists() and rd(ROOT / "single.json")["slots"] == 1
        ledger.PAIR = ROOT / "eligibility"
        ledger.PAIR.mkdir(exist_ok=True)
        gate = ledger.PAIR / "verified.json"
        record = dict(
            pair_run=False,
            allowed_slots=1,
            reason=rd(ROOT / "single.json")["reason"],
            proof=sha(ROOT / "single.json"),
        )
        if not gate.exists():
            dump(gate, record)
        assert rd(gate) == record
        return 1
    return PAIR_CHECK()


def configure():
    """Only this process gets the new paths. Other controllers retain their pinned imports."""
    single.CMD = single.CMD.replace("node25.py", "serial29.py")
    single.NEW = twin.NEW = ledger.NEW = APP
    twin.PAIR = ledger.PAIR = sequence.PAIR = PAIR
    twin.NODE = twin.NODE.replace("pairnode25.py", "twin29.py")
    twin.FILES = [single.HERE / "pair_policy25.py", ROOT / "twin29.py"]
    twin.send = sync
    twin.choose = pair_specs
    ledger.ROOT = sequence.ROOT = ROOT
    ledger.PLAN = PLAN
    ledger.HERE = ROOT
    ledger.CLAIMS = sequence.CLAIMS = ROOT / "claims"
    ledger.WAVES = sequence.WAVES = ROOT / "waves"
    ledger.CURRENT = sequence.CURRENT = ROOT / "current.json"
    ledger.safe = sequence.safe = signed
    ledger.verified_pair = pair_slots
    sequence.ENTRY = ENTRY
    roster = rd(PLAN)
    twin.JOBS = {s["model"]: s for s in roster.values() if s["ex"] == "E08"}
    assert set(twin.JOBS) == set(ORDER)


def main_e08():
    for m in ORDER:
        s = twin.JOBS[m]
        k = s["id"]
        q = rd(single.LEDGER)
        validate(q, rd(PLAN))
        r = q["jobs"][k]
        if r["stage"] in ("verified", "investigate"):
            continue
        assert r["stage"] == "fit" and not r.get("score") and not r.get("session")
        assert m not in q.get("model_hold", {})
        signed()
        result = single.launch(s, False)
        with single.locked() as q:
            j = q["jobs"][k]
            assert j["stage"] == "training" and j["owner"] == "pc"
            reason = anomaly(q["jobs"], k, result)
            if not single.acceptable(result):
                reason = "E08 matched baseline"
            j.update(
                stage="investigate" if reason else "verified",
                score=result,
                closed_at=now(),
            )
            if reason:
                j["reason"] = reason
                q.setdefault("model_hold", {})[m] = dict(at=now(), id=k, reason=reason)
        print(
            now(),
            "E08",
            k,
            result["case_pct"],
            result["zero"],
            result["train_mean"],
            result["matched_mean"],
            reason,
            flush=True,
        )
    dump(
        ROOT / "e08.json",
        dict(
            at=now(),
            jobs={m: rd(single.LEDGER)["jobs"][s["id"]] for m, s in twin.JOBS.items()},
        ),
    )


def resume():
    with (single.O / "pc-single.lock").open("a") as pc:
        fcntl.flock(pc, fcntl.LOCK_EX)
        if not SIGN.exists():
            freeze()
        configure()
        ledger.arm()
        signed()
        main_e08()
    gate = rd(single.LEDGER)
    if not (ROOT / "single.json").exists() and not (PAIR / "verified.json").exists():
        signed()
        assert not PAIR.exists()
        blocked = set(gate.get("model_hold", {})) & {"transolver", "meshgraphnet"}
        if blocked:
            dump(ROOT / "single.json", dict(at=now(), slots=1, reason=sorted(blocked)))
        else:
            twin.main()
    if (PAIR / "verified.json").exists():
        with single.locked() as q:
            for k in pair_policy25.IDS:
                job = q["jobs"][k]
                reason = anomaly(q["jobs"], k, job["score"])
                if reason:
                    job.update(stage="investigate", reason=reason)
                    q.setdefault("model_hold", {})[job["spec"]["model"]] = dict(
                        id=k, at=now(), reason=reason
                    )
    sequence.main()


def monitor():
    with (D / "resume.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (D / "complete.json").exists():
            if list(D.glob("issue-*.json")):
                raise RuntimeError("unresolved pilot")
            if (D / "global.json").exists() and rd(D / "global.json")[
                "decision"
            ] == "retain":
                print("No change. Original main gate kept.", flush=True)
                return
            forbid()
            time.sleep(4)
        assert verified()["decision"] == "adopt"
        resume()


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--monitor"]
    try:
        monitor()
    except Exception:
        dump(
            D / ("issue-resume-" + str(time.time_ns()) + ".json"),
            dict(at=now(), trace=traceback.format_exc()),
        )
        raise
