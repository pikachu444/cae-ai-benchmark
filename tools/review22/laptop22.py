"""One notebook slot. Observe E01 recovery once, then consume the reserved IDs in order."""

import fcntl, os, time, traceback, json, subprocess as sp, uuid
import laptop21 as old
from context import rd, dump, sha, now, record
from assign22 import (
    Y,
    NEW,
    ALL,
    FIRST,
    WANTED,
    active,
    candidate,
    pending_claim,
    promote,
    locked,
)
from owners21 import APP, L, O
from datetime import datetime

PC = "RTX3060"
AUTH = sha(NEW)
PEAK = rd(NEW)["peak"]


def command(action, key, *args):
    assert key in WANTED and action in ("run", "status", "stop")
    assert not args or str(uuid.UUID(args[0])) == args[0]
    if key == FIRST:
        assert action != "run"
        return old.command(action, key, *args)
    return old.SSH + [
        " ".join(
            (old.ENTRY.replace("node21.py", "node22.py"), action, AUTH, key, *args)
        )
    ]


def probe(key):
    try:
        return json.loads(
            sp.check_output(command("status", key), timeout=24, stderr=sp.DEVNULL)
        )
    except (sp.SubprocessError, ValueError):
        return None


def request_stop(key):
    return (
        old.stop_requested(key)
        or (Y / "STOP").exists()
        or (Y / "runs" / key / "STOP").exists()
    )


def publish(text, **data):
    old.publish(text, **data)
    dump(Y / "pc.json", dict(at=now(), message=text, **data))


def fetch(key, session):
    work = O / key
    files = [
        "run.json",
        "state.json",
        "result.json",
        "checkpoint.pt",
        "fields.pt",
        "timing22.jsonl",
    ]
    folder = "main21" if key == FIRST else "main22"
    app = APP if key == FIRST else NEW
    cmd = f"cd CAE-Oracle/review20/{folder}/{key}\n" + "".join(
        f"get {name}\n" for name in files
    )
    for i in range(3):
        try:
            sp.run(
                ["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", old.HOST],
                input=cmd,
                text=True,
                timeout=900,
                check=True,
                cwd=work,
            )
            break
        except sp.SubprocessError:
            if i == 2:
                raise
            time.sleep(12)
    assert rd(work / "result.json")["machine"] == PC
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(old.V / "tools/review16") + ":" + os.environ["TORCHPATH"],
    )
    sp.run(
        [
            os.environ["TORCHPY"],
            "-Bu",
            str(old.BASE / "score21.py"),
            str(work),
            str(app),
            session,
        ],
        env=env,
        check=True,
        cwd=old.V,
    )
    with locked() as q:
        row = q["claims"][key]
        assert row["session"] == session and active(q) == key
        row.update(verified=sha(work / "verified.json"), ended=now(), machine=PC)
    print(now(), key, "received and rescored", flush=True)


def supervise(key, session):
    work = O / key
    work.mkdir(exist_ok=True)
    proc = None
    if key != FIRST:
        log = work / (session + ".log")
        with log.open("xb") as out:
            proc = sp.Popen(
                command("run", key, session),
                stdout=out,
                stderr=sp.STDOUT,
                stdin=sp.DEVNULL,
            )
    while True:
        time.sleep(3)
        code = (
            proc.poll()
            if proc
            else (
                int((Y / "recovered.exit").read_text())
                if (Y / "recovered.exit").exists()
                else None
            )
        )
        if proc and code == 73:
            r = json.loads(log.read_bytes())
            assert (
                r["started"] is False
                and r["available"] < PEAK[ALL[key]["model"]] + 500000000
            )
            with locked() as q:
                assert active(q) == key and q["claims"][key]["session"] == session
                dump(work / (session + ".refused.json"), dict(at=now(), response=r))
                q["claims"][key] = pending_claim()
            return
        s = probe(key)
        if s is None:
            publish(f"{key} 연결 재확인 중. 배정 유지, 재실행 금지.")
            time.sleep(12)
            continue
        if "job" not in s:
            if code is not None:
                raise RuntimeError("start unconfirmed")
            continue
        j = s["job"]
        assert (
            j["spec"] == ALL[key]
            and j["session"] == session
            and j["manifest"] == (sha(APP) if key == FIRST else AUTH)
        )
        if not (work / "started.json").exists():
            dump(work / "started.json", j)
            print(now(), key, "started", j["started"], j["available"], flush=True)
        if (
            request_stop(key)
            and not s["stop"]
            and not (work / "stop-sent.json").exists()
        ):
            dump(work / "stop-sent.json", dict(session=session, at=now()))
            sp.run(command("stop", key, session), timeout=25, check=True)
        stage = s.get("state", {}).get("stage", "loading")
        start = datetime.fromtimestamp(j["started"], old.KST).strftime("%m/%d %H:%M:%S")
        step = s.get("state", {}).get("step", 0)
        publish(
            f"{key} · {start} KST 시작 · 시작 Available {j['available'] / 1e9:.3f} GB · {stage} {step:,}/8,000 · 현재 {s['free'] / 1e9:.3f} GB · Kaggle 제외",
            **s,
        )
        if stage == "complete":
            if proc and code is None:
                proc.wait(timeout=60)
            fetch(key, session)
            return
        if code is not None and code != 255:
            raise RuntimeError(f"worker exit {code}")
        if (
            code == 255
            and time.time() - s.get("state", {}).get("at", j["started"]) > 240
            and stage != "pause"
        ):
            raise RuntimeError("no heartbeat")
        time.sleep(8)


def main():
    assert __debug__ and rd(Y / "split.json")["manifest"] == AUTH
    with (O / "pc-single.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record(
            Y / "pc-controller",
            dict(manifest=AUTH, allocation=sha(Y / "split.json"), predecessor=sha(L)),
        )
        with locked() as q:
            assert active(q) == FIRST
            session = q["claims"][FIRST]["session"]
        supervise(FIRST, session)
        while True:
            with locked() as q:
                assert active(q) is None
                key = candidate(q)
                done = sum(bool(q["claims"][k].get("verified")) for k in WANTED)
            if not key:
                assert done == len(WANTED)
                publish(f"노트북 {done}건 검증장 회수·검산 완료.")
                return
            if request_stop(key):
                raise InterruptedError()
            s = probe(key)
            if s is None:
                publish(f"{key} 연결 대기. 신규 실행 없음.")
                time.sleep(15)
                continue
            assert not s["exists"] and not s["stop"]
            peak = PEAK[ALL[key]["model"]]
            with locked() as q:
                session = promote(q, key, s["free"], peak)
            if not session:
                publish(
                    f"노트북 {done}/39건 검산. {key} 메모리 대기 · {s['free'] / 1e9:.3f} GB / {(peak + 500000000) / 1e9:.3f} GB",
                    key=key,
                    **s,
                )
                time.sleep(12)
                continue
            supervise(key, session)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        publish(
            "노트북 후속 배정 보류. 현재 ID를 보호합니다.", error=type(exc).__name__
        )
        raise SystemExit(1)
