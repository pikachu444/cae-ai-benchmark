"""Measure all four remaining E08 architectures before eligible single-slot training."""

import json, os, sys, statistics, uuid, subprocess as sp, fcntl, time, traceback
from pathlib import Path
from context import dump, sha, rd, table, now, commit, V
from lane24 import (
    JOBS,
    baseline,
    acceptable,
    Q,
    PLAN0,
    check_gate,
    ROUTE,
    SSH,
    ENTRY,
    HOST,
    NEW,
    FIXED,
    R,
    O,
    send,
)
from build24 import SUPPORTED
from worker25 import windows_source, score_source
from memory25 import assessment
from register22 import pc_entry
import register22
from local16 import data
from contextlib import contextmanager

OUT = V / "out/review25"
HERE = Path(__file__).resolve().parent
LEDGER = OUT / "owners.json"
CMD = ENTRY.replace("node21.py", "node25.py")
GEO = JOBS["geotransolver"]["id"]
LITE = JOBS["lite-5M"]["id"]


@contextmanager
def locked():
    with (OUT / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        q = rd(LEDGER)
        before = rd(LEDGER)
        yield q
        if q != before:
            q["at"] = now()
            dump(LEDGER, q)


def set_job(key, stage, **kw):
    with locked() as q:
        r = q["jobs"][key]
        assert r["owner"] == "pc"
        r.update(stage=stage, **kw)
    print(now(), key, stage, flush=True)


def prepare():
    from owners21 import ALL, L
    from lane24 import CRASH

    assert not LEDGER.exists()
    for n, text in [("node25.py", windows_source()), ("verify25.py", score_source())]:
        (OUT / n).write_text(text)
    send([OUT / "node25.py", HERE / "memory25.py"])
    existing = rd(L)["claims"]
    q = {}
    for key, s in {**ALL, **CRASH}.items():
        row = existing.get(key, {})
        owner = (
            "pc"
            if key in {j["id"] for j in JOBS.values()}
            or row.get("owner") in ("pc", "pc-reserved")
            else ("k1-stop" if key in CRASH else "waiting")
        )
        q[key] = dict(
            owner=owner, spec=s, stage="verified" if row.get("verified") else "reserved"
        )
    q[LITE]["stage"] = "finishing"
    dump(
        LEDGER, dict(at=now(), jobs=q, old=sha(L), legacy=sha(ROUTE), stop=check_gate())
    )
    dump(
        OUT / "setup.json",
        dict(
            code=commit(),
            worker=sha(OUT / "node25.py"),
            verify=sha(OUT / "verify25.py"),
            meter=sha(HERE / "memory25.py"),
            controller=sha(__file__),
            at=now(),
        ),
    )


def manifest(folder, key, spec, session, peak):
    app = rd(NEW)
    setup = rd(OUT / "setup.json")
    assert app["commit"] == FIXED and app["files"]["kaggle.zip"] == PLAN0["zip_sha256"]
    if spec["ex"] == "E08":
        root = data("E08")
        files = rd(root / "ready.json")
        receipt = rd(R / "datasets/dynamic/receipt.json")
        assert (
            sha(root / "ready.json") == receipt["manifest"]
            and receipt["sha256"] == PLAN0["data"]["sha256"]
        )
        meta = rd(root / "E08.json")
        selected = {
            k + ".pt": files[k + ".pt"] for k in ["E08", *meta["train"], *meta["val"]]
        }
        e = dict(
            group="dynamic",
            train=meta["train"],
            val=meta["val"],
            geometry={},
            files=selected,
            data=receipt["sha256"],
        )
    else:
        e = app["examples"][spec["ex"]]
    app["files"].update(
        {
            "node25.py": setup["worker"],
            "memory25.py": setup["meter"],
            "adapt19.py": sha(Q / "adapt19.py"),
        }
    )
    app.update(
        examples={spec["ex"]: e},
        jobs={key: spec},
        peak={spec["model"]: peak},
        launcher=setup["code"],
        pc_owner=key,
        session=session,
        policy="live25",
    )
    path = folder / "manifest.json"
    dump(path, app)
    digest = sha(path)
    target = OUT / ("approved25-" + str(uuid.UUID(digest[:32])) + ".json")
    target.write_bytes(path.read_bytes())
    send([target])
    return digest


def fetch(work, key, names):
    text = (
        "cd CAE-Oracle/review20/main25/"
        + key
        + "\n"
        + "".join("get " + n + "\n" for n in names)
    )
    sp.run(
        ["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", HOST],
        cwd=work,
        input=text,
        text=True,
        check=True,
        timeout=1200,
    )


def profile(work):
    r = rd(work / "result.json")
    events = [json.loads(l) for l in (work / "timing22.jsonl").read_text().splitlines()]
    ticks = [e for e in events if e["kind"] == "sample"]
    measured = [e for e in events if e["kind"] == "pause"]
    paused = 0
    for e in measured:
        restart = next(a for a in events if a["t"] > e["t"] and a["kind"] == "ready")
        paused += restart["t"] - e["t"]
    wall = r.get("ended", (work / "result.json").stat().st_mtime) - r["started"]
    if r["updates"] == 200:
        wall = rd(work / "state.json")["at"] - r["started"]
    watch = []
    for line in (OUT / "windows.jsonl").read_bytes().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        j = d["jobs"].get(work.name)
        if j and "hard_s" in j and j.get("s_step") and j["stage"] == "training":
            watch.append((j["hard_s"], j["s_step"]))
    slow = [v for h, v in watch if h >= 10]
    fast = [v for h, v in watch if h < 10]
    ratio = (
        statistics.median(slow) / statistics.median(fast)
        if len(slow) >= 2 and len(fast) >= 2
        else None
    )
    return dict(
        peak=max([r.get("peak_working_set", 0)] + [e["peak"] for e in ticks]),
        allocated=max([r.get("peak_allocated", 0)] + [e["allocated"] for e in ticks]),
        reserved=max([r.get("peak_reserved", 0)] + [e["reserved"] for e in ticks]),
        s_step=r["seconds"] / r["updates"],
        validation=r["validation_s"],
        pause_s=paused,
        wall_s=wall,
        pauses=len(measured),
        ratio=ratio,
        decision=assessment(paused, wall, ratio, len(slow) >= 2),
    )


def collect(log, key, sess, probe):
    work = log if probe else O / key
    names = ["state.json", "run.json", "result.json", "timing22.jsonl"]
    if not probe:
        names += ["checkpoint.pt", "fields.pt"]
    fetch(work, key, names)
    r = rd(work / "result.json")
    job = rd(work / "run.json")
    state = rd(work / "state.json")
    assert job["session"] == sess == r["session"] and job == rd(log / "started.json")
    assert (
        sha(log / "manifest.json") == job["manifest"]
        and sha(work / "run.json") == r["config_sha256"]
    )
    assert (
        state["result_sha256"] == sha(work / "result.json") and job["spec"] == r["spec"]
    )
    info = profile(work)
    dump(log / "cost.json", info)
    if probe:
        assert (
            r["updates"] == state["step"] == 200
            and state["stage"] == "measured"
            and len(r["trace"]) == 1
        )
        return info
    dump(work / "started.json", job)
    assert sha(OUT / "verify25.py") == rd(OUT / "setup.json")["verify"]
    sp.run(
        [
            os.environ["TORCHPY"],
            "-Bu",
            str(OUT / "verify25.py"),
            str(work),
            str(log / "manifest.json"),
            sess,
        ],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH=str(V / "tools/review16") + ":" + os.environ["TORCHPATH"],
        ),
        cwd=V,
        check=True,
    )
    register22.RUNS = OUT / "runs"
    verified = sha(work / "verified.json")
    row = pc_entry(key, dict(session=sess, verified=verified))
    row.update(baseline(), verified=verified, solo=True)
    table(log / "validation.csv", [row])
    return row


def remote(action, digest, key, *args):
    return SSH + [" ".join([CMD, action, digest, key, *args])]


def launch(s, probe):
    ident = s["id"]
    key = ("probe25-" if probe else "") + ident
    log = OUT / key
    log.mkdir()
    if not probe:
        (O / key).mkdir()
    sess = str(uuid.uuid4())
    q = rd(LEDGER)["jobs"][ident]
    assert q["owner"] == "pc" and q["stage"] == ("reserved" if probe else "fit")
    digest = manifest(log, key, s, sess, 0 if probe else q["cost"]["peak"])
    check_gate()
    remote_state = json.loads(
        sp.check_output(remote("status", digest, key), timeout=35)
    )
    assert not remote_state["exists"] and not remote_state["stop"]
    assert not (OUT / "STOP").exists()
    set_job(
        ident,
        "probe" if probe else "training",
        session=sess,
        manifest=digest,
        start=now(),
    )
    with (log / "launch.log").open("xb") as out:
        proc = sp.Popen(
            remote("run", digest, key, sess),
            stdin=sp.DEVNULL,
            stdout=out,
            stderr=sp.STDOUT,
        )
    while True:
        time.sleep(5)
        code = proc.poll()
        try:
            stat = json.loads(
                sp.check_output(remote("status", digest, key), timeout=35)
            )
        except (sp.SubprocessError, ValueError):
            continue
        if "job" not in stat:
            if code is not None:
                raise RuntimeError("no launch confirmation")
            continue
        cfg = stat["job"]
        assert cfg["session"] == sess and cfg["manifest"] == digest and cfg["spec"] == s
        if not (log / "started.json").exists():
            dump(log / "started.json", cfg)
            set_job(
                ident,
                "probe" if probe else "training",
                run_id=cfg["run_id"],
                started=cfg["started"],
                free=cfg["available"],
            )
        dump(OUT / "pc.json", dict(at=now(), key=key, **stat))
        if (
            any((p / "STOP").exists() for p in [OUT, log, Q, O, R])
            and not stat["stop"]
            and not (log / "sent.json").exists()
        ):
            dump(log / "sent.json", dict(at=now(), session=sess))
            sp.run(remote("stop", digest, key, sess), timeout=25, check=True)
        state = stat.get("state", {})
        if state.get("stage") in ("measured", "complete"):
            if code is None:
                proc.wait(timeout=75)
            return collect(log, key, sess, probe)
        if code is not None and code != 255:
            fetch(
                log,
                key,
                [
                    "worker-"
                    + str(
                        max(
                            0,
                            len(
                                [
                                    v
                                    for v in stat.get("events", [])
                                    if v["kind"] == "launch"
                                ]
                            )
                            - 1,
                        )
                    )
                    + ".log"
                ],
            )
            raise RuntimeError(f"worker exit {code}")
        if (
            code == 255
            and time.time() - state.get("at", cfg["started"]) > 240
            and state.get("stage") != "pause"
        ):
            raise RuntimeError("status uncertain, do not relaunch")


def run():
    mutex = (O / "pc-single.lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX)
    prior_job = rd(ROUTE)["models"]["lite-5M"]
    assert prior_job["stage"] in ("verified", "investigate") and prior_job["score"][
        "verified"
    ] == sha(O / LITE / "verified.json")
    assert (Q / ("probe24-" + GEO) / "handoff25").is_file() and rd(ROUTE)["models"][
        "geotransolver"
    ]["stage"] == "reserved"
    set_job(LITE, prior_job["stage"], score=prior_job["score"])
    for model in SUPPORTED[1:]:
        spec = JOBS[model]
        r = rd(LEDGER)["jobs"][spec["id"]]
        if r["stage"] != "reserved":
            assert r["stage"] in ("fit", "next_kaggle", "verified", "investigate")
            continue
        cost = launch(spec, True)
        set_job(
            spec["id"], "fit" if cost["decision"] == "fit" else "next_kaggle", cost=cost
        )
    dump(OUT / "measured.json", dict(at=now(), snapshot=rd(LEDGER)))
    for model in SUPPORTED[1:]:
        spec = JOBS[model]
        if rd(LEDGER)["jobs"][spec["id"]]["stage"] != "fit":
            continue
        row = launch(spec, False)
        set_job(spec["id"], "verified" if acceptable(row) else "investigate", score=row)
    dump(OUT / "first_wave.json", dict(at=now(), snapshot=rd(LEDGER)))


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "setup":
        prepare()
    elif sys.argv[1] == "run":
        try:
            run()
        except Exception as exc:
            dump(
                OUT / "issue.json",
                dict(
                    at=now(),
                    kind=type(exc).__name__,
                    frames=[
                        (x.name, x.lineno)
                        for x in traceback.extract_tb(exc.__traceback__)
                    ],
                ),
            )
            raise
