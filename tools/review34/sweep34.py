"""One laptop slot, one authorized pilot per ID. No Kaggle operations."""

import json, subprocess, sys, time, traceback, math
from guard34 import (
    D,
    LOCK,
    mutex,
    PC,
    AR,
    GEO as CURRENT,
    PIN,
    RULE,
    P,
    C,
    check_closed,
)
from context import rd, sha, now, table, dump, record, commit, rows
from policy34 import schedule, key, INITIAL, RATES, MODELS, EXAMPLES
from prep34 import GPU, original, PREP, sync_wave, GEO, stage

REF = D / "reference.csv"


def pair_checks(a, b, x):
    assert x in (0.25, 0.5, 2, 4)
    for field in (
        "ex",
        "track",
        "model",
        "seed",
        "machine",
        "arm",
        "batch",
        "updates",
        "role",
        "initial",
        "order",
        "cases",
        "zero",
        "train_mean",
        "matched_mean",
    ):
        assert a[field] == b[field], field
    assert (
        a["run_id"] != b["run_id"]
        and a["session"] != b["session"]
        and a["config"] != b["config"]
    )
    assert a["rate"] * x == b["rate"] and b["updates"] == 800
    assert math.isfinite(b["case_pct"]) and b["case_pct"] >= 0


def audit(task):
    m, e, s, x = task
    k = key(*task)
    w = GPU / k
    app = rd(w / "manifest.json")
    row = rd(w / "receipt.json")
    cfg, base, src = original(m, e, s)
    pair_checks(base, row, x)
    assert (
        app["examples"] == cfg["examples"]
        and app["experiment"]["scales"] == cfg["experiment"]["scales"]
    )
    assert (
        rd(w / "installed.json")["digest"]
        == sha(w / "manifest.json")
        == rd(w / "run.json")["manifest"]
    )
    assert rd(w / "verified.json")["scored"]["case_pct"] == row["case_pct"]
    assert row["config"] == sha(w / "run.json") and row["proof"] == sha(
        w / "verified.json"
    )
    assert rd(w / "verified.json")["result"] == sha(w / "result.json")
    if m == GEO:
        assert (
            rd(w / "initial.json")["radii"]
            == rd(src / "initial.json")["radii"]
            == [[0.05, 8], [0.25, 32]]
        )
    # Require the LR trace to have changed, including the two optimizer groups of Crashtral.
    before = rd(src / "result.json")["trace"][0]["lr"]
    after = rd(w / "result.json")["trace"][0]["lr"]
    assert len(before) == len(after) > 0
    assert all((b - a) * (x - 1) > 0 for a, b in zip(before, after)), (before, after)
    return dict(**row, multiplier=x, reference=base["case_pct"])


def remote(action, k, *args):
    import follow29 as f

    cmd = (
        f.WORKER.replace("gpu29.py", "gpu34.py")
        if k.startswith("lr34-geotransolver-")
        else f.WORKER
    )
    return f.SSH + [" ".join([cmd, action, sha(GPU / k / "manifest.json"), k, *args])]


def preflight(seed):
    import resume29 as r

    assert seed in (41, 42)
    assert sha(RULE) == rd(PREP)["rule"] == PIN and rd(PREP)["reference"] == sha(REF)
    assert not (D / "STOP").exists() and not list(P.glob("issue-*.json"))
    assert r.signed()["operator_stop"]
    book = rd(r.single.LEDGER)
    assert (
        book["lr34"]["stage"] == "pilot"
        and book["lr34"]["ar"] == rd(D / "ar.json")["verified"]
    )
    assert not any(
        j["owner"] == "pc" and j["stage"] in ("training", "measuring", "probe")
        for j in book["jobs"].values()
    )
    assert all(
        book["jobs"][k]["stage"] == "fit"
        for k, s in rd(r.PLAN).items()
        if s["ex"] == "E08" and k not in (CURRENT, AR)
    )
    assert rd(PREP)["verifier"] == sha(P / "verify29.py")


def warm():
    assert sha(RULE) == PIN
    for m in (GEO, "lite-29M"):
        task = next(t for t in INITIAL if t[0] == m)
        k = key(*task)
        info = json.loads(subprocess.check_output(remote("status", k), timeout=60))
        assert not info["exists"] and not info["stop"]
    print("Windows preflight passed, no launch")


def replay():
    """Only reconcile tasks belonging to an already authorized branch."""
    base = {
        (r["model"], r["ex"], int(r["seed"])): float(r["case_pct"]) for r in rows(REF)
    }
    assert len(base) == 24 and sha(REF) == rd(PREP)["reference"]
    done = {}
    while True:
        todo, choice = schedule(base, {k: r["case_pct"] for k, r in done.items()})
        existing = [t for t in todo if (GPU / key(*t) / "receipt.json").exists()]
        if not existing:
            break
        for t in existing:
            done[t] = audit(t)
    assert {path.parent.name for path in GPU.glob("*/receipt.json")} == {
        key(*k) for k in done
    }
    return done, todo, choice


def run():
    import follow29 as f
    import resume29 as r

    while not (D / "ar.json").exists():
        assert not (D / "handoff-incident.json").exists() and not (D / "STOP").exists()
        time.sleep(3)
    with mutex(r.single.O / "pc-single.lock", True):
        r.configure()
        preflight(41)
        for k in (AR, CURRENT):
            check_closed(k, rd(PC / "owners.json"))
        f.GPU = f.lane.GPU = GPU
        f.lane.D = D
        f.lane.preflight = preflight
        f.lane.remote = remote
        f.lane.collect = f.collect
        assert not (D / "complete.json").exists()
        while True:
            done, todo, choice = replay()
            if done:
                table(D / "validation.csv", list(done.values()))
            if not todo:
                break
            outstanding = [
                t for t in todo if not (GPU / key(*t) / "installed.json").exists()
            ]
            if outstanding:
                preflight(outstanding[0][2])
                sync_wave(outstanding)
            for task in todo:
                k = key(*task)
                w = GPU / k
                assert (
                    sha(stage(task))
                    == sha(w / "manifest.json")
                    == rd(w / "installed.json")["digest"]
                )
                assert rd(w / "installed.json")["plan"] == sha(PREP)
                if task in INITIAL:
                    assert sha(w / "manifest.json") == rd(PREP)["items"][k]
                with r.single.locked() as q:
                    state = q["lr34"]
                    assert state["stage"] == "pilot" and state["owner"] == "pc"
                    assert k not in q["jobs"]
                    pg = state.setdefault("pilots", {})
                    claim = dict(
                        owner="pc",
                        session=rd(w / "manifest.json")["session"],
                        hash=sha(w / "manifest.json"),
                    )
                    assert pg.setdefault(k, claim) == claim
                    state.update(current=k, at=now())
                f.lane.execute(k, task[2])
                done[task] = audit(task)
                table(D / "validation.csv", list(done.values()))
                print(now(), k, done[task]["case_pct"], len(done), flush=True)
        assert (
            len(choice) == 6
            and len(done) >= 24
            and all(v.get("rate") for v in choice.values())
        )
        dump(
            D / "complete.json",
            dict(
                at=now(),
                rule=PIN,
                selection=choice,
                reference=sha(REF),
                validation=sha(D / "validation.csv"),
                count=len(done),
                code=commit(),
                source=sha(__file__),
            ),
        )
        with r.single.locked() as q:
            q["lr34"].update(
                stage="validated",
                proof=sha(D / "complete.json"),
                current=None,
                at=now(),
            )
        print(now(), choice, flush=True)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--warm"]:
        warm()
    elif sys.argv[1:] == ["--check"]:
        a, b, c = replay()
        print(len(a), len(b), c)
    elif sys.argv[1:] == ["--sweep"]:
        with mutex(D / "sweep.lock"):
            try:
                run()
            except Exception:
                dump(
                    D / ("incident-" + str(time.time_ns()) + ".json"),
                    dict(at=now(), trace=traceback.format_exc()),
                )
                raise
    else:
        raise ValueError("mode")
