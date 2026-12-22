"""Durable Oracle claim, exact manifest and independent score verification for each Windows job."""

import json
import os
import subprocess as sp
import uuid

import register22
from install26 import cases, sources
from lane24 import Y
from lane25 import FIXED, NEW, OUT, O, Q, R, baseline, locked
from ownership26 import HERE, LEDGER, ROOT, confirm
from pair25 import baselines
from policy26 import next_failure, slots
from register22 import PC, timing
from routing26 import anomaly, next_work, validate
from routing26 import held as held_now
from rules25 import inventory

from context import V, commit, dump, now, rd, sha, table

PAIR = OUT / "pair"
PLAN = ROOT / "roster.json"
CURRENT = ROOT / "current.json"
CLAIMS = ROOT / "claims"
WAVES = ROOT / "waves"


def audit(k, job, claim):
    s = job["spec"]
    assert k == claim["spec"]["id"] == s["id"] and s == claim["spec"]
    assert claim["owner"] == job["owner"] == "pc"
    assert job["stage"] in ("measuring", "training")
    assert all(job[name] == claim[name] for name in ("session", "run_id"))
    assert job["manifest"] == claim["digest"] == sha(CLAIMS / k / "manifest.json")
    assert not job.get("score")


def verified_pair():
    proof = rd(PAIR / "verified.json")
    state = rd(PAIR / "status.json")
    assert state["phase"] == "complete" and state["decision"] == proof["decision"]
    assert all(r["done"] for r in state["jobs"].values())
    assert len(proof["verified"]) == 2
    for k, h in proof["verified"].items():
        assert (
            h
            == sha(O / k / "verified.json")
            == rd(LEDGER)["jobs"][k]["score"]["verified"]
        )
    return slots(state)


def safe():
    assert not any((p / "STOP").exists() for p in (ROOT, OUT, Q, O, R, Y))
    assert sha(OUT / "verify25.py") == rd(OUT / "setup.json")["verify"]
    assert rd(ROOT / "installed.json")["files"] == sources()[1]
    assert sha(PLAN) == rd(ROOT / "armed.json")["roster"]
    return confirm()


def arm():
    if not PLAN.exists():
        dump(PLAN, {s["id"]: s for s in inventory()[0]})
    validate(rd(LEDGER), rd(PLAN))
    for p in (CLAIMS, WAVES):
        p.mkdir(exist_ok=True)
    assert rd(OUT / "allocation.json")["priority"] == []
    assert rd(ROOT / "e09-handoff.json")["proof"]["operator_stop"]
    if not (ROOT / "armed.json").exists():
        dump(
            ROOT / "armed.json",
            dict(
                at=now(),
                commit=commit(),
                roster=sha(PLAN),
                setup=sha(ROOT / "installed.json"),
                files={
                    p.name: sha(p)
                    for p in HERE.glob("*.py")
                    if not p.name.startswith("test_")
                },
            ),
        )
    safe()


def initialize():
    allowed = verified_pair()
    with locked() as q:
        jobs = validate(q, rd(PLAN))
        held = held_now(q, jobs, baseline()["matched_mean"])
        if "continuous26" not in q:
            q["continuous26"] = dict(
                slots=allowed,
                pair=sha(PAIR / "verified.json"),
                at=now(),
                failure=next_failure({}, None),
                wave=None,
                completed=[],
                downgrade=None,
            )
        assert q["continuous26"]["slots"] <= allowed
        for r in jobs.values():
            if (
                r["owner"] == "pc"
                and r["stage"] == "reserved"
                and r["spec"]["model"] in held
                and r["spec"]["model"] != "geotransolver"
            ):
                r.update(
                    stage="diagnose", reason="E08 validation at or above matched mean"
                )
        q["held"] = sorted(held)


def package(spec, solo):
    k = spec["id"]
    folder = CLAIMS / k
    if (folder / "claim.json").exists():
        c = rd(folder / "claim.json")
        assert c["spec"] == spec and sha(folder / "manifest.json") == c["digest"]
        return c
    assert not (O / k).exists() and not (OUT / k).exists()
    folder.mkdir(exist_ok=True)
    app = rd(NEW)
    assert app["commit"] == FIXED
    meta = cases(spec["ex"])
    source = rd(ROOT / "installed.json")
    app["files"].update(source["files"])
    peak = (
        rd(OUT / "summary.json")["probes"].get(spec["model"], {}).get("peak")
        or app["peak"][spec["model"]]
    )
    session = str(uuid.uuid4())
    rid = str(uuid.uuid4())
    app.update(
        examples={spec["ex"]: meta},
        jobs={k: spec},
        peak={spec["model"]: peak},
        launcher=source["code"],
        pc_owner=k,
        session=session,
        run_id=rid,
        policy="live25",
        coordinator=commit(),
        solo=solo,
    )
    path = folder / "manifest.json"
    dump(path, app)
    digest = sha(path)
    c = dict(
        session=session, run_id=rid, digest=digest, spec=spec, owner="pc", solo=solo
    )
    (folder / ("approved26-" + str(uuid.UUID(digest[:32])) + ".json")).write_bytes(
        path.read_bytes()
    )
    dump(folder / "claim.json", c)
    return c


def files(wave):
    refs = []
    for k, c in wave["claims"].items():
        path = CLAIMS / k / ("approved26-" + str(uuid.UUID(c["digest"][:32])) + ".json")
        assert sha(path) == c["digest"]
        refs.append(path)
    return refs


def wave_path(digest):
    return WAVES / ("wave26-" + digest + ".json")


def check_wave(digest):
    path = wave_path(digest)
    assert sha(path) == digest
    wave = rd(path)
    q = rd(LEDGER)
    assert q["continuous26"]["wave"] == digest
    jobs = validate(q, rd(PLAN))
    blocked = held_now(q, jobs, baseline()["matched_mean"])
    for k, c in wave["claims"].items():
        audit(k, jobs[k], c)
        assert c["spec"]["model"] not in blocked
    return wave


def claim():
    safe()
    with locked() as q:
        lane = q["continuous26"]
        if lane["wave"]:
            return lane["wave"]
        assert not lane["failure"]["block"]
        jobs = validate(q, rd(PLAN))
        held = held_now(q, jobs, baseline()["matched_mean"])
        q["held"] = sorted(held)
        mode, keys = next_work(q, jobs, held, lane["slots"])
        if not keys:
            return
        result = {}
        for k in keys:
            j = jobs[k]
            assert (
                not (O / k / "verified.json").exists()
                and not (CLAIMS / k / "STOP").exists()
            )
            c = package(j["spec"], lane["slots"] == 1)
            if mode == "continue":
                assert c["session"] == j["session"] and c["run_id"] == j["run_id"]
                c["profile"] = j["profile"]
            j.update(
                session=c["session"],
                run_id=c["run_id"],
                manifest=c["digest"],
                stage="measuring" if mode == "measure" else "training",
                assigned=now(),
            )
            if len(keys) == 2:
                j["overlap"] = True
            result[k] = c
        wave = dict(
            policy="continuous26",
            mode=mode,
            claims=result,
            at=now(),
            slots=lane["slots"],
            source=sha(HERE / "station26.py"),
            code=commit(),
            session=str(uuid.uuid4()),
        )
        p = WAVES / (wave["session"] + ".json")
        dump(p, wave)
        digest = sha(p)
        p.rename(wave_path(digest))
        lane["wave"] = digest
        return digest


def rescore(k, c):
    work = O / k
    audit(k, rd(LEDGER)["jobs"][k], c)
    config = rd(work / "run.json")
    assert all(config[n] == c[n] for n in ("spec", "session", "run_id"))
    assert config["manifest"] == c["digest"] and config["commit"] == FIXED
    assert config == rd(CLAIMS / k / "started.json")
    if not (work / "verified.json").exists():
        sp.run(
            [
                os.environ["TORCHPY"],
                "-Bu",
                str(OUT / "verify25.py"),
                str(work),
                str(CLAIMS / k / "manifest.json"),
                c["session"],
            ],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                PYTHONPATH=str(V / "tools/review16") + ":" + os.environ["TORCHPATH"],
            ),
            cwd=V,
            check=True,
        )
    v = rd(work / "verified.json")
    assert v["result"] == sha(work / "result.json") and v["config"] == sha(
        work / "run.json"
    )
    r = rd(work / "result.json")
    assert r["checkpoint_sha256"] == sha(work / "checkpoint.pt") and r[
        "fields_sha256"
    ] == sha(work / "fields.pt")
    assert sha(work / "fields.scored.csv") == v["scored"]["detail"]
    log = [
        json.loads(line)
        for line in (work / "timing22.jsonl").read_bytes().splitlines()
        if line.endswith(b"}")
    ]
    # Prefer the actual, signed memory wait counters. A planned 200-step handoff is not a RAM pause.
    meter = timing(
        config,
        dict(step=r["updates"], elapsed=r["seconds"], validation_s=r["validation_s"]),
        [e for e in log if e["kind"] != "pause"],
        r["ended"],
    )
    opt = rd(LEDGER)["jobs"][k]
    solo = not opt.get("overlap", False)
    holds = opt["remote_holds"]
    meter.update(
        ram_stops=len(holds),
        ram_wait_s=sum(holds.values()),
        ram_reload_measured_s=None,
        solo=solo,
        time_comparable=solo,
        verified=sha(work / "verified.json"),
        **baselines(config["spec"]["ex"], [x["id"] for x in r["validation"]]),
    )
    dump(work / "started.json", config)
    register22.RUNS = ROOT / "runs"
    dest = register22.ensure_run(
        k, PC, dict(config, solo=solo, time_comparable=solo), work / "started.json"
    )
    row = register22.record_validation(rd(dest), r, v["scored"], meter)
    table(CLAIMS / k / "validation.csv", [row])
    return row


def close_wave(digest, terminal, results):
    wave = check_wave(digest)
    assert set(results) == set(wave["claims"])
    with locked() as q:
        lane = q["continuous26"]
        assert lane["wave"] == digest
        if terminal.get("fallback"):
            lane.update(slots=1, downgrade=terminal["fallback"])
        for k, record in results.items():
            j = q["jobs"][k]
            audit(k, j, wave["claims"][k])
            if record["stage"] == "verified":
                problem = anomaly(q["jobs"], k, record["score"])
                if problem:
                    record.update(stage="investigate", reason=problem)
            if record["stage"] in ("investigate", "quarantined"):
                q.setdefault("model_hold", {})[j["spec"]["model"]] = dict(
                    id=k, reason=record["reason"], at=now()
                )
            j.update(record, closed_at=now())
            if record["stage"] == "next_kaggle":
                j["owner"] = "k2-candidate"
            if (
                record["stage"] in ("quarantined", "stopped")
                or record.get("reason") == "out_of_memory"
            ):
                lane["failure"] = next_failure(
                    lane["failure"], record.get("reason", "stopped")
                )
                lane["failure"]["block"] |= record["stage"] == "stopped"
            if record["stage"] == "verified" and not lane["failure"]["block"]:
                lane["failure"] = next_failure({}, None)
        lane["completed"].append(digest)
        lane["wave"] = None
    dump(
        WAVES / (digest + ".closed"), dict(at=now(), results=results, hash=sha(LEDGER))
    )
    return rd(LEDGER)["continuous26"]
