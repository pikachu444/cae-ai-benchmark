"""Oracle owns assignment. A failed or ambiguous SSH launch retains the reservation."""

import fcntl, subprocess as sp, time, os, json, uuid, traceback
from datetime import datetime, timedelta, timezone
from context import V, now, rd, dump, sha, record
from owners21 import O, APP, BASE, locked, claim, next_pc, R, MODELS, L

HOST = os.environ["CAE_LAPTOP"]
SSH = [
    "ssh",
    "-oBatchMode=yes",
    "-oConnectTimeout=7",
    "-oServerAliveInterval=12",
    "-oServerAliveCountMax=4",
    HOST,
]
ENTRY = r"cd /d C:\Users\pikac\CAE-Oracle\review20 && C:\SourceCodes\crashtral-study\.venv\Scripts\python.exe -Bu node21.py"
MARK = V / "out/status00-!000000021pc.md"
DIR = O / "pc-controller"
KST = timezone(timedelta(hours=9))
DIGEST = sha(APP)
PEAK = rd(APP)["peak"]


def command(action, key, *args):
    assert key in rd(APP)["jobs"] and action in ("run", "status", "stop")
    assert not args or str(uuid.UUID(args[0])) == args[0]
    return SSH + [" ".join((ENTRY, action, DIGEST, key, *args))]


def publish(text, **data):
    stamp = datetime.now(KST).strftime("%m/%d %H:%M:%S")
    dump(O / "pc.json", dict(at=now(), message=text, **data))
    tmp = MARK.with_suffix(".tmp")
    tmp.write_text(f"### 21차 노트북 · {stamp} KST\n{text}\n")
    tmp.replace(MARK)


def probe(key):
    try:
        return json.loads(
            sp.check_output(command("status", key), timeout=22, stderr=sp.DEVNULL)
        )
    except (sp.SubprocessError, ValueError):
        return None


def stop_requested(key):
    return any(
        (d / "STOP").exists() for d in [O, O / key, R, R.parent / "review9", DIR]
    )


def receive(key, session):
    work = O / key
    files = ["run.json", "state.json", "result.json", "checkpoint.pt", "fields.pt"]
    cmd = f"cd CAE-Oracle/review20/main21/{key}\n" + "".join(
        f"get {f}\n" for f in files
    )
    for attempt in range(3):
        try:
            sp.run(
                ["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", HOST],
                input=cmd,
                text=True,
                timeout=900,
                check=True,
                cwd=work,
            )
            break
        except sp.SubprocessError:
            if attempt == 2:
                raise
            time.sleep(15)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=str(V / "tools/review16") + ":" + os.environ["TORCHPATH"],
    )
    sp.run(
        [
            os.environ["TORCHPY"],
            "-Bu",
            str(BASE / "score21.py"),
            str(work),
            str(APP),
            session,
        ],
        env=env,
        check=True,
        cwd=V,
    )
    with locked() as ledger:
        entry = ledger["claims"][key]
        assert entry["session"] == session and entry["owner"] == "pc"
        entry["verified"] = sha(work / "verified.json")
        entry["ended"] = now()
    print(now(), key, "rescored", flush=True)


def supervise(spec, session):
    key = spec["id"]
    work = O / key
    work.mkdir(exist_ok=True)
    log = work / (session + ".log")
    with log.open("xb") as out:
        proc = sp.Popen(
            command("run", key, session), stdout=out, stderr=sp.STDOUT, stdin=sp.DEVNULL
        )
    while True:
        time.sleep(5)
        code = proc.poll()
        if code == 73:
            refused = json.loads(log.read_bytes())
            assert (
                refused["started"] is False
                and refused["available"] < PEAK[spec["model"]] + 500_000_000
            )
            with locked() as ledger:
                item = ledger["claims"].pop(key)
                assert item["owner"] == "pc" and item["session"] == session
                dump(
                    work / (session + ".refused.json"),
                    dict(at=now(), entry=item, refused=refused),
                )
            return
        status = probe(key)
        if status is None:
            publish(
                f"{key} 연결 확인 중. 배정은 유지하며 재실행하지 않습니다.",
                session=session,
            )
            time.sleep(12)
            continue
        if "job" not in status:
            if code is not None:
                raise RuntimeError("launch not confirmed")
            continue
        job = status["job"]
        assert (
            job["spec"] == spec
            and job["session"] == session
            and job["manifest"] == DIGEST
        )
        if not (work / "started.json").exists():
            dump(work / "started.json", job)
            print(now(), key, "started", job["started"], job["available"], flush=True)
        if (
            stop_requested(key)
            and not status["stop"]
            and not (work / "stop-sent.json").exists()
        ):
            dump(work / "stop-sent.json", dict(at=now(), session=session))
            sp.run(command("stop", key, session), timeout=25, check=True)
        state = status.get("state", {})
        stage = state.get("stage", "loading")
        started = datetime.fromtimestamp(job["started"], KST).strftime("%m/%d %H:%M:%S")
        publish(
            f"{key} · {started} KST 시작 · 시작 Available {job['available'] / 1e9:.3f} GB · {stage} {state.get('step', 0):,}/8,000 · 현재 {status['free'] / 1e9:.3f} GB · Kaggle 제외",
            **status,
        )
        if stage == "complete":
            if code is None:
                proc.wait(timeout=45)
            receive(key, session)
            return
        if code is not None and code != 255:
            raise RuntimeError(f"PC returned {code}")
        if (
            code == 255
            and time.time() - state.get("at", job["started"]) > 240
            and stage != "pause"
        ):
            raise RuntimeError("disconnected without fresh evidence")
        time.sleep(6)


def main():
    with (O / "pc-single.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record(
            DIR, dict(manifest=DIGEST, models=MODELS, margin=500000000, ledger=sha(L))
        )
        while True:
            with locked() as q:
                spec = next_pc(q)
                assert not any(
                    x["owner"] == "pc" and not x.get("verified")
                    for x in q["claims"].values()
                )
                completed = sum(
                    bool(q["claims"].get(k, {}).get("verified"))
                    for k in rd(APP)["jobs"]
                )
            if completed == 26:
                publish("대상 26건 회수·검산 완료")
                return
            if not spec:
                publish("선행 모델 회수·검산 대기")
                time.sleep(25)
                continue
            key = spec["id"]
            if stop_requested(key):
                raise InterruptedError()
            status = probe(key)
            if status is None:
                publish(f"{key} 연결 확인 대기. 배정 없음.")
                time.sleep(25)
                continue
            assert not status["stop"] and not status["exists"]
            required = PEAK[spec["model"]] + 500_000_000
            free = status["free"]
            if free < required:
                publish(
                    f"{key} 시작 대기 · Available {free / 1e9:.3f} GB / 필요 {required / 1e9:.3f} GB · 노트북 실행 0건 · 배정 전",
                    key=key,
                    required=required,
                    **status,
                )
                time.sleep(13)
                continue
            session = str(uuid.uuid4())
            with locked() as q:
                if next_pc(q) != spec:
                    continue
                claim(q, [spec], "pc", session)
            publish(
                f"{key} 독점 배정 · 노트북에서 시작 직전 메모리 재확인 중",
                session=session,
            )
            supervise(spec, session)


if __name__ == "__main__":
    assert __debug__
    try:
        main()
    except Exception as err:
        traceback.print_exc()
        publish(
            "노트북 신규 배정 중지. 기존 배정과 로그 보존.", error=type(err).__name__
        )
        raise SystemExit(1)
