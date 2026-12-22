"""Run the existing notebook roster after the E02 test. A network retry never resubmits a job."""

import fcntl
import json
import subprocess as sp
import time
import traceback

from install26 import ENTRY, REMOTE
from lane25 import LEDGER, OUT, SSH, O, fetch, locked, send
from ledger26 import (
    CLAIMS,
    CURRENT,
    PAIR,
    ROOT,
    WAVES,
    arm,
    check_wave,
    claim,
    close_wave,
    files,
    initialize,
    rescore,
    safe,
    wave_path,
)
from policy26 import reconnect

from context import commit, dump, now, rd, sha


def log(stage, **kw):
    info = dict(at=now(), stage=stage, **kw)
    with (ROOT / "events.jsonl").open("a") as f:
        print(json.dumps(info), file=f)
    print(info, flush=True)


def connection(blocked, reason=None):
    p = ROOT / "connection.json"
    if not p.exists() or rd(p)["blocked"] != blocked:
        dump(p, dict(blocked=blocked, at=now(), reason=reason))
        log("connection_held" if blocked else "connection_confirmed", reason=reason)


def stop_needed(wave):
    return any(
        (p / "STOP").exists()
        for p in [
            ROOT,
            O,
            OUT,
            OUT.parent / "review10",
            OUT.parent / "review24",
            *[CLAIMS / k for k in wave["claims"]],
        ]
    )


def command(command):
    return json.loads(sp.check_output(SSH + [command], timeout=50))


def inspect(digest):
    return command(ENTRY + " status " + digest)


def ensure_sent(refs):
    names = [f.name for f in refs]
    assert all(
        p.parent in (WAVES, *(CLAIMS / k for k in rd(LEDGER)["jobs"])) for p in refs
    )
    code = (
        "import hashlib,json,pathlib;print(json.dumps({n:hashlib.sha256(pathlib.Path(n).read_bytes()).hexdigest() for n in "
        + repr(names)
        + " if pathlib.Path(n).is_file()}))"
    )
    stored = command(REMOTE + ' -B -c "' + code + '"')
    assert all(stored.get(f.name, sha(f)) == sha(f) for f in refs)
    missing = [p for p in refs if p.name not in stored]
    if missing:
        send(missing)


def verified_start(digest):
    safe()
    wave = check_wave(digest)
    assert not stop_needed(wave)
    ok = command(ENTRY + " check " + digest)
    assert ok["ok"]
    return ok


def submit(digest, attempt, boot):
    wave = check_wave(digest)
    safe()
    assert not stop_needed(wave)
    mark = WAVES / f"{digest}.launch-{attempt}"
    with mark.open("x") as f:
        json.dump(
            dict(time=now(), boot=boot, wave=digest, attempt=attempt, source=commit()),
            f,
        )
    log(
        "start_authorized" if attempt == 0 else "recover_same_run",
        wave=digest,
        attempt=attempt,
        boot=boot,
        ids=list(wave["claims"]),
        run_ids=[c["run_id"] for c in wave["claims"].values()],
    )
    with (WAVES / f"{digest}.{attempt}.log").open("xb") as out:
        return sp.Popen(
            SSH + [ENTRY + " start " + digest],
            stdin=sp.DEVNULL,
            stdout=out,
            stderr=sp.STDOUT,
        )


def snapshot(digest, wave, snap):
    assert snap["wave"] == digest and set(snap["states"]) == set(wave["claims"])
    for k, c in wave["claims"].items():
        st = snap["states"][k]
        if "job" not in st:
            continue
        job = st["job"]
        assert (
            all(job[n] == c[n] for n in ("session", "run_id", "spec"))
            and job["manifest"] == c["digest"]
        )
        start = CLAIMS / k / "started.json"
        if not start.exists():
            dump(start, job)
            log(
                "received",
                id=k,
                mode=wave["mode"],
                run_id=c["run_id"],
                session=c["session"],
                start=job["started"],
            )
        assert rd(start) == job
        if (
            st.get("state", {}).get("step", 0) > 0
            and not (CLAIMS / k / "first-step.json").exists()
        ):
            dump(CLAIMS / k / "first-step.json", st["state"])
            log(
                "first_step_confirmed",
                id=k,
                run_id=c["run_id"],
                step=st["state"]["step"],
            )
    dump(CURRENT, dict(at=now(), **snap))


def same_boot(first, second):
    # Windows derives psutil boot time from wall clock minus uptime. Independent
    # reads of the same boot jitter by fractions of a millisecond.
    return first is not None and abs(first - second) < 1.0


def monitor(digest):
    wave = check_wave(digest)
    proc = None
    count = 0
    sent = False
    offline = 0
    last_boot = None
    while True:
        try:
            if not sent:
                ensure_sent([*files(wave), wave_path(digest)])
                sent = True
            s = inspect(digest)
            snapshot(digest, wave, s)
            connection(False)
            offline = 0
            if not same_boot(last_boot, s["boot"]):
                count = 0
                last_boot = s["boot"]
            count = 0 if s["active"] else count + 1
            launches = sorted(WAVES.glob(digest + ".launch-*"))
            action = reconnect(s, digest, count)
            if action == "collect":
                return s["terminal"]
            if stop_needed(wave):
                if s["active"] and not (WAVES / (digest + ".stop")).exists():
                    dump(WAVES / (digest + ".stop"), dict(at=now()))
                    sp.run(SSH + [ENTRY + " stop " + digest], check=True, timeout=45)
                raise InterruptedError("operator stop")
            if action == "hold":
                raise RuntimeError("unconfirmed checkpoint, session or owner")
            if proc is not None and proc.poll() not in (None, 0, 255):
                if not s["active"]:
                    raise RuntimeError(
                        f"supervisor exit {proc.returncode}, no terminal receipt"
                    )
            if action == "resume" or (action == "confirm" and not launches):
                if proc is not None and proc.poll() is None:
                    time.sleep(5)
                    continue
                if launches:
                    # Never restart from a missing run. A supervisor must have written its
                    # claim, or a PC reboot must have happened since the launch attempt.
                    before = max(rd(path)["boot"] for path in launches)
                    if (
                        not any(x.get("job") for x in s["states"].values())
                        and same_boot(before, s["boot"])
                    ):
                        raise RuntimeError("previous launch delivery unknown, no retry")
                ok = verified_start(digest)
                if not same_boot(ok["boot"], s["boot"]):
                    count = 0
                    continue
                proc = submit(digest, len(launches), ok["boot"])
                count = 0
            time.sleep(7 if wave["mode"] == "measure" else 12)
        except (sp.CalledProcessError, sp.TimeoutExpired, json.JSONDecodeError) as e:
            if isinstance(e, sp.CalledProcessError) and e.returncode not in (255,):
                raise
            count = 0
            offline += 1
            connection(True, type(e).__name__)
            time.sleep(min(60, 8 * offline))


def real_holds(k):
    assert k in rd(LEDGER)["jobs"]
    expr = (
        "import json,pathlib;p=pathlib.Path('main25')/"
        + repr(k)
        + "/'holds26.json';print(p.read_text() if p.exists() else '{}')"
    )
    return command(REMOTE + ' -B -c "' + expr + '"')


def recover_files(k, c):
    work = O / k
    work.mkdir(exist_ok=True)
    if (CLAIMS / k / "result.json").exists():
        row = rd(CLAIMS / k / "result.json")
        assert row["verified"] == sha(work / "verified.json")
        return row
    while True:
        try:
            holds = real_holds(k)
            fetch(
                work,
                k,
                [
                    "run.json",
                    "state.json",
                    "result.json",
                    "checkpoint.pt",
                    "fields.pt",
                    "timing22.jsonl",
                ],
            )
            connection(False)
            break
        except (sp.CalledProcessError, sp.TimeoutExpired) as err:
            if isinstance(err, sp.CalledProcessError) and err.returncode != 255:
                raise
            connection(True, "result_transfer")
            time.sleep(15)
    with locked() as q:
        q["jobs"][k]["remote_holds"] = holds
    row = rescore(k, c)
    dump(CLAIMS / k / "result.json", row)
    return row


def finalize(digest, terminal):
    wave = check_wave(digest)
    received = {}
    assert set(terminal["results"]) == set(wave["claims"])
    for k, outcome in terminal["results"].items():
        state = outcome["stage"]
        assert state in (
            "complete",
            "profiled",
            "parked",
            "next_kaggle",
            "quarantined",
            "stopped",
        )
        if state == "complete":
            try:
                score = recover_files(k, wave["claims"][k])
                received[k] = dict(stage="verified", score=score)
            except (AssertionError, ValueError, sp.CalledProcessError) as e:
                if isinstance(e, sp.CalledProcessError) and e.returncode == 255:
                    raise
                file = CLAIMS / k / "verification-error.json"
                dump(file, dict(at=now(), trace=traceback.format_exc()))
                received[k] = dict(
                    stage="quarantined", reason="verification_" + type(e).__name__
                )
        else:
            received[k] = outcome
        log(
            "outcome",
            id=k,
            run_id=wave["claims"][k]["run_id"],
            stage_observed=received[k]["stage"],
            reason=received[k].get("reason"),
            verified=received[k].get("score", {}).get("verified"),
        )
    return close_wave(digest, terminal, received)


def main():
    gate = (ROOT / "oracle.lock").open("a")
    fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
    arm()
    log("armed", after="pair25", commit=commit())
    while not (PAIR / "verified.json").exists():
        if (ROOT / "STOP").exists():
            return
        if any((OUT / n).exists() for n in ["issue.json", "pair-issue.json"]):
            raise RuntimeError("prior wave requires reconciliation")
        time.sleep(3)
    pc = (O / "pc-single.lock").open("a")
    fcntl.flock(pc, fcntl.LOCK_EX)
    initialize()
    while True:
        digest = claim()
        if not digest:
            log("drained", held=rd(LEDGER)["held"])
            return
        terminal = monitor(digest)
        lane = finalize(digest, terminal)
        if lane["failure"]["block"]:
            raise RuntimeError(
                "repeated failure or manual stop: " + str(lane["failure"]["cause"])
            )


if __name__ == "__main__":
    assert __debug__
    try:
        main()
    except Exception as exc:
        issue = ROOT / ("issue-" + str(time.time_ns()) + ".json")
        dump(
            issue, dict(at=now(), kind=type(exc).__name__, trace=traceback.format_exc())
        )
        raise
