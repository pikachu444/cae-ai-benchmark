"""Give the update-count test one turn on the notebook, between two main jobs.

The two dispatchers take turns with the lock out/review25/lock. This program takes the same lock
in the same way (lane36.ahead) and keeps it until all test runs are over. It writes only in its
own folder. It lets go only when the notebook reports that nothing of this test is running.

    drive39.py --prepare   write plan.json and application.json, send nothing
    drive39.py --run
"""

import json
import subprocess as sp
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import compare37 as compare
import lane36 as geo
from install26 import REMOTE
from laptop21 import HOST, SSH
from revision36 import configure

from context import V, dump, now, rd, sha

HERE = Path(__file__).resolve().parent
SOURCE = V / "out/review38/main-transolver/application.json"
E05 = "eq38-r16-p1_dynamic-transolver-E05-s41"
E01 = "eq38-z29-r16-p1_dynamic-transolver-E01-s41"
RUNS = [
    ("long39-lite-5M-E05-24k", "r16-p1_dynamic-lite-5M-E05-s41", 24000),
    ("long39-transolver-E05-24k", E05, 24000),
    ("long39-transolver-E05-8k", E05, 8000),
    ("long39-lite-5M-E01-24k", "r16-p1_dynamic-lite-5M-E01-s41", 24000),
    ("long39-transolver-E01-24k", E01, 24000),
    ("long39-transolver-E01-8k", E01, 8000),
]
KEEP = ("result.json", "run.json", "state.json", "fields.pt", "checkpoint.pt", "timing22.jsonl")


def prepare():
    app = rd(SOURCE)
    jobs = {}
    for key, source, n in RUNS:
        spec = app["jobs"][source]
        assert (spec["updates"], spec["batch"], spec["seed"]) == (8000, 1, 41)
        jobs[key] = dict(id=key, spec=spec, updates=n)
    if not (HERE / "application.json").exists():
        (HERE / "application.json").write_bytes(SOURCE.read_bytes())
    assert sha(HERE / "application.json") == sha(SOURCE)
    body = dict(application=sha(SOURCE), runner=sha(HERE / "long39.py"), jobs=jobs)
    if not (HERE / "plan.json").exists():
        dump(HERE / "plan.json", body)
    assert rd(HERE / "plan.json") == body, "plan.json belongs to another version"


def sftp(text, cwd):
    sp.run(["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", HOST], cwd=cwd,
           input=text, text=True, check=True, timeout=1200, stdout=sp.DEVNULL)


def install():
    sftp("cd CAE-Oracle/review20\n-mkdir long39\nput long39.py\n"
         "put plan.json long39/plan.json\nput application.json long39/application.json\n", HERE)


def remote(action, key, **kw):
    return SSH + [f"{REMOTE} -Bu long39.py {action} {key}"]


def status(key):
    return json.loads(sp.check_output(remote("status", key), timeout=60))


def note(**kw):
    kw = dict(at=now(), **kw)
    with (HERE / "events.jsonl").open("a") as f:
        print(json.dumps(kw), file=f)
    print(kw, flush=True)


def follow(key):
    """Start once, start again only when the notebook says nothing runs and there is no fault."""
    proc, quiet, starts, seen = None, 0, 0, None
    while True:
        try:
            s = status(key)
        except (sp.SubprocessError, ValueError) as e:
            note(id=key, stage="no_connection", kind=type(e).__name__)
            quiet = 0
            time.sleep(30)
            continue
        dump(HERE / "current.json", dict(at_oracle=now(), id=key, **s))
        if s["last"] and s["last"]["step"] != seen:
            seen = s["last"]["step"]
            note(id=key, stage="checked", **{k: s["last"][k] for k in
                 ("step", "objective", "relative_pct", "rmse_mm", "train_pct", "train_mm", "elapsed")})
        if s["active"]:
            quiet = 0
        elif s["done"]:
            return True
        elif s["fault"] or (HERE / "STOP").exists():
            note(id=key, stage="ended_without_result", status=s)
            return False
        else:
            quiet += 1
            if quiet >= 2 and (proc is None or proc.poll() is not None):
                if starts >= 5:
                    note(id=key, stage="gave_up", status=s)
                    return False
                starts, quiet = starts + 1, 0
                note(id=key, stage="start", attempt=starts)
                with (HERE / "ssh.log").open("ab") as log:
                    proc = sp.Popen(remote("start", key), stdin=sp.DEVNULL, stdout=log, stderr=log)
        time.sleep(10)


def collect(key):
    work = HERE / "runs" / key
    work.mkdir(parents=True, exist_ok=True)
    sftp(f"cd CAE-Oracle/review20/long39/{key}\n" + "".join(f"get {n}\n" for n in KEEP), work)
    r = rd(work / "result.json")
    assert r["fields_sha256"] == sha(work / "fields.pt")
    assert r["checkpoint_sha256"] == sha(work / "checkpoint.pt")
    note(id=key, stage="finished", relative_pct=r["relative_pct"], rmse_mm=r["rmse_mm"],
         train_pct=r["train_pct"], seconds=r["seconds"], convergence=r["convergence"])


def finished(key):
    return (HERE / "runs" / key / "result.json").exists()


def run():
    prepare()
    assert not (HERE / "STOP").exists()
    r = configure()
    compare.guard()
    install()
    note(stage="waiting_for_turn")
    with contextmanager(geo.ahead)(r, compare.guard) as (owner, wave):
        note(stage="turn", after=owner)
        for key, _, _ in RUNS:
            if finished(key) or (HERE / "STOP").exists():
                continue
            # Whatever goes wrong here, the lock stays until the notebook is free.
            while True:
                try:
                    if follow(key):
                        collect(key)
                    break
                except Exception:
                    note(id=key, stage="retry", trace=traceback.format_exc()[-500:])
                    time.sleep(30)
        note(stage="turn_over")


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    else:
        assert sys.argv[1:] == ["--run"]
        run()
