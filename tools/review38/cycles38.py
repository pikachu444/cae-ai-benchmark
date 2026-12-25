"""One lock for the review 38 books and the GeoTransolver book, one notebook job at a time.

    python cycles38.py --check      read the queue and print the plan, no change
    python cycles38.py --approved   run docs/PROTOCOL38.md
    python cycles38.py --parent     keep the unchanged jobs of the signed roster going

`--parent` waits for the present dispatcher to finish and first collects a job it left under way.
That dispatcher ends as soon as every model left is on hold, and its own restart would close the
waiting jobs of the held models for good.
"""

import sys
import time
import traceback
from contextlib import contextmanager
from copy import deepcopy

import compare37 as compare
import lane36 as geo
from guard34 import D as LAST
from guard34 import mutex
from lane25 import O, locked
from phone38 import light
from policy38 import (
    CLOSED,
    RATES,
    WAITING,
    choose,
    dynamic,
    hold,
    quiet,
    release,
    retire,
    unfinished,
)
from revision36 import BOOK, EXAMPLES, PLAN, ROOT, SUB, configure, validate
from rollout37 import fresh, replacement
from rollout38 import D, Equal, application
from steady38 import steady

from context import commit, dump, now, rd, sha


def check():
    """Everything `run` decides, on copies of the live records."""
    q = compare.guard()
    book, sub = deepcopy(q), rd(SUB)
    lane = q["continuous26"]
    print("main book under way:", bool(lane["wave"]), "blocked:", lane["failure"]["block"])
    for model in sorted({j["spec"]["model"] for j in q["jobs"].values()}):
        stages = [j["stage"] for j in q["jobs"].values() if j["spec"]["model"] == model]
        print(
            " ",
            model,
            {s: stages.count(s) for s in sorted(set(stages))},
            q["model_hold"].get(model),
        )
    print("released here:", release(book, now()), "GeoTransolver:", release(sub, now()))
    for model in RATES:
        if "revision" in q.get("output38", {}).get(model, {}):
            Equal(model).safe()
            print(model, "already switched, its book is intact")
            continue
        jobs = dynamic(q["jobs"], model)
        redo = sorted(j["spec"]["ex"] for j in jobs.values() if j["stage"] in CLOSED)
        print(model, "finished before:", redo, "can switch now:", quiet(q, model))
        app, links = application(model)
        assert set(links) == set(jobs), "roster and book list different main jobs"
        trial = deepcopy(q)
        if hold(trial, model, now()):
            retire(trial, model, {k: trial["jobs"][k] for k in links})
            validate(trial, rd(PLAN))
            validate(replacement(trial, links, fresh(app, links)), app["jobs"])
            print(" ", len(links), "new jobs fit the roster")
    print("GeoTransolver has work:", unfinished(sub))


def drained(book):
    """True when --parent has nothing left. GeoTransolver 09 is the last job of all (owner, 12-24)."""
    return not book["continuous26"]["wave"] and not any(
        j["owner"] == "pc"
        and j["stage"] in (*WAITING, "measuring", "training")
        and j["spec"]["model"] not in book["model_hold"]
        for j in book["jobs"].values()
    )


def cycle():
    assert (compare.D / "closure.json").exists(), "review 37 still owns the notebook"
    r = configure()
    steady(r.sequence)
    compare.guard()
    ledger, worker = geo.isolated(r)
    light(steady(worker))
    ledger.next_work = choose(EXAMPLES)
    books = {m: Equal(m) for m in RATES}
    enabled, turn = [], 0
    while True:
        assert not (D / "STOP").exists()
        # Reserve first: a model released before that could start one more job with the old setting.
        for m, b in books.items():
            if m in enabled:
                with b.own() as q:
                    release(q, now())
            elif b.sign.exists() or b.reserve():
                b.enable(r)
                enabled.append(m)
                print(now(), "enabled", m, flush=True)
        with locked() as q:
            release(q, now())
        with geo.own() as q:
            release(q, now())
        ready = [m for m in enabled if books[m].ready()]
        last = unfinished(rd(SUB))
        if not ready and len(enabled) == len(books) and last and drained(rd(BOOK)):
            ready = ["geotransolver"]
        if not ready:
            if len(enabled) == len(books) and not last:
                break
            time.sleep(2)
            continue
        broken = [m for m in ready if m in books and rd(books[m].book)["continuous26"]["wave"]]
        if broken:  # a run that was cut off is finished before a new one starts
            chosen = broken[0]
        else:
            chosen = ready[turn % len(ready)]
            turn += 1
        with contextmanager(geo.ahead)(r, compare.guard) as (owner, wave):
            if chosen == "geotransolver":
                done = geo.one(ledger, worker, owner, wave)
            else:
                done = books[chosen].one(owner, wave)
        print(now(), "returned", done, flush=True)
        time.sleep(3)
    dump(D / "closure.json", dict(at=now(), code=commit(), parent=sha(BOOK)))


def parent():
    """Main book with its signed scripts and rules. Only the wait after an accuracy finding goes."""
    with mutex(LAST / "successor.lock", True):
        with mutex(O / "pc-single.lock", True), mutex(ROOT / "oracle.lock"):
            r = configure()
            light(steady(r.sequence))
            lane = rd(BOOK)["continuous26"]
            assert not lane["failure"]["block"], "needs a look first"
            if lane["wave"]:
                # The last dispatcher died while this job ran. claim() hands the same job back,
                # and monitor() follows a live run without a second start.
                print(now(), "taking over", lane["wave"], flush=True)
            while True:
                assert not (D / "STOP").exists()
                with locked() as q:
                    switched = [m for m in RATES if "revision" in q.get("output38", {}).get(m, {})]
                    if len(switched) == len(RATES):
                        release(q, now())
                wave = r.ledger.claim()
                if wave:
                    state = r.sequence.finalize(wave, r.sequence.monitor(wave))
                    assert not state["failure"]["block"], state["failure"]["cause"]
                elif (D / "closure.json").exists():
                    return
                else:
                    time.sleep(10)


def guarded(work):
    D.mkdir(parents=True, exist_ok=True)
    try:
        work()
    except Exception:
        dump(
            D / f"issue-{time.time_ns()}.json",
            dict(at=now(), trace=traceback.format_exc(), code=commit()),
        )
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--parent"]:
        guarded(parent)
    else:
        assert sys.argv[1:] == ["--approved"]
        D.mkdir(parents=True, exist_ok=True)
        with (
            mutex(geo.D / "revision.lock"),
            mutex(compare.D / "cycles.lock"),
            mutex(D / "cycles.lock"),
        ):
            guarded(cycle)
