"""Handoff after the outstanding session, with late assignment under the shared lock."""

import os, time, subprocess, shutil, fcntl, traceback
import dispatch19, plan16, queue16, operator21
from schedule19 import PREVIOUS, CHECK, inventory, HERE, code, evidence
from local16 import D
from context import V, rd, dump, sha, now, record, table
from gate16 import read_scores
from hold16 import verify_hold
from owners21 import O, R, PRIOR, PLAN, APP, B, locked, claim, remaining, ready, L, BASE
from extend21 import K, OUT as EXT

NOTICE = V / "out/status00-!000000021kg.md"
DIR = O / "kaggle-controller"


def notice(message):
    tmp = NOTICE.with_suffix(".tmp")
    tmp.write_text(f"### 21차 Kaggle · {now()}\n{message}\n")
    tmp.replace(NOTICE)


def public_name(original):
    assert original in rd(PLAN)
    return original.replace("-r19-", "-r21-")


def guard():
    ready()
    dispatch19.check()
    assert not (DIR / "STOP").exists()
    assert rd(O / "tests.json")["sources"] == sources()
    verify_hold()


def sources():
    return {
        p.name: sha(p)
        for p in BASE.glob("*.py")
        if p.stem
        in (
            "owners21",
            "queue21",
            "operator21",
            "extend21",
            "laptop21",
            "node21",
            "score21",
            "paired21",
            "test21",
        )
    }


def handoff():
    guard()
    marker = D / "STOP"
    hold = rd(PRIOR / "hold.json")
    assert hold["wave"] == K.name == PREVIOUS[-1]
    assert marker.read_text() == "superseded19-next-only " + sha(K / "run.json")
    assert (sha(marker), marker.stat().st_ino, marker.stat().st_mtime_ns) == (
        hold["sha"],
        hold["ino"],
        hold["mtime"],
    )
    assert not (K / "STOP").exists() and (B / "resume-issue.json").exists()
    assert rd(EXT / "verified.json")["verified"] == sha(K / "verified.json")
    assert rd(EXT / "closed.json")["restored"] and rd(K / "closed.json")[
        "extension"
    ] == sha(EXT / "closed.json")
    for name in PREVIOUS:
        f = R / name
        assert (
            rd(f / "terminal.json")["state"] == "complete"
            and rd(f / "closed.json")["restored"]
        )
        assert len(read_scores(name)) == rd(f / "verified.json")["count"] == 4
    assert not (O / "superseded16.stop").exists()
    marker.rename(O / "superseded16.stop")
    dump(
        O / "handoff.json",
        dict(
            at=now(),
            session=K.name,
            verified=sha(K / "verified.json"),
            prior=sha(B / "resume-issue.json"),
        ),
    )


def receipt(original):
    return DIR / (public_name(original) + ".json")


def tasks(name):
    guard()
    assert rd(O / "handoff.json")["verified"] == sha(K / "verified.json")
    ledger = rd(L)
    for n, (group, jobs) in rd(PLAN).items():
        if public_name(n) == name:
            reserved = rd(receipt(n))
            assert reserved["original"] == sha(PLAN) and reserved["name"] == n
            assigned = [
                s for s in jobs if ledger["claims"][s["id"]]["owner"] == "kaggle"
            ]
            assert assigned == reserved["jobs"] and assigned
            for s in assigned:
                row = ledger["claims"][s["id"]]
                assert row["session"] == n and "verified" not in row
            return group, assigned
        assert all(
            ledger["claims"][s["id"]].get("verified")
            for s in jobs
            if ledger["claims"][s["id"]]["owner"] == "kaggle"
        )
    raise ValueError(name)


base_layout = plan16.layout


def layout(name):
    return dict(
        base_layout(name),
        decision19=sha(HERE / "policy19.json"),
        controller19=code(),
        trace19=evidence(),
        tests19=sha(PRIOR / "tested.json"),
        manifest19=sha(PLAN),
        reservation21=sha(DIR / (name + ".json")),
        checks21=sha(O / "tests.json"),
    )


def install():
    assert plan16.tasks.__module__ == "plan16"
    plan16.tasks = tasks
    plan16.layout = layout
    plan16.code_for = dispatch19.source
    queue16.submit = operator21.submit


def need(original, jobs):
    # Before a claim, only use the estimate. Require equality with plan16.bound after taking ownership.
    import math

    group = rd(PLAN)[original][0]
    _, loads = plan16.allocate(jobs, plan16.estimates())
    factor = (
        2.6
        if group in ("side", "beam", "phone", "thermal", "housing")
        or original.endswith("-tube")
        else 1.85
    )
    return min(42000, max(3600, math.ceil(max(loads) * factor + 1450)))


def reserve(n):
    name = public_name(n)
    assert not (R / name).exists() and not receipt(n).exists()
    while True:
        guard()
        queue16.active()
        if shutil.disk_usage(V).free < 8 * 2**30:
            raise RuntimeError("receiver space")
        budget = queue16.quota()
        with locked() as q:
            jobs = remaining(n, q)
            assert jobs
            seconds = need(n, jobs)
            if (
                not budget["reserved_s"]
                and budget["allowed_s"] - budget["used_s"] >= seconds + 90
            ):
                claim(q, jobs, "kaggle", n)
                dump(
                    receipt(n),
                    dict(
                        name=n,
                        at=now(),
                        original=sha(PLAN),
                        jobs=jobs,
                        bound=seconds,
                        quota=budget,
                    ),
                )
                break
        notice(
            f"{name} 쿼터 대기. 잔여 {(budget['allowed_s'] - budget['used_s']) / 3600:.2f} h, 필요 {(seconds + 90) / 3600:.2f} h. 배정 전입니다."
        )
        time.sleep(90)
    assert plan16.bound(name) == seconds
    return jobs


def finish(n, jobs):
    name = public_name(n)
    rows = read_scores(name)
    assert {x["id"] for x in rows} == {x["id"] for x in jobs} and len(rows) == len(jobs)
    assert rd(R / name / "verified.json")["count"] == len(rows)
    with locked() as q:
        for s in jobs:
            item = q["claims"][s["id"]]
            assert item["owner"] == "kaggle" and item["session"] == n
            item.update(verified=sha(R / name / "verified.json"), ended=now())


def update():
    full, _ = inventory()
    ledger = rd(L)
    ids = {r["id"] for r in full}
    rows = []
    for w in [*PREVIOUS, *[public_name(n) for n in rd(PLAN) if n != CHECK]]:
        if not (R / w / "verified.json").exists():
            continue
        for r in read_scores(w):
            assert int(r["updates"]) == 8000
            ids.remove(r["id"])
            rows.append(dict(wave=w, **r))
    for key, res in ledger["claims"].items():
        if res["owner"] == "pc" and res.get("verified"):
            proof = O / key / "verified.json"
            assert sha(proof) == res["verified"]
            row = rd(proof)["scored"]
            assert key == row["id"] and row["updates"] == 8000
            ids.remove(key)
            rows.append(dict(wave="pc21", **row))
    table(O / "validation.csv", rows)
    dump(
        O / "progress.json",
        dict(
            at=now(),
            verified=len(rows),
            pending=len(ids),
            sha=sha(O / "validation.csv"),
            independent=False,
        ),
    )
    return len(rows)


def compare():
    paths = [
        str(BASE),
        str(HERE),
        str(V / "tools/decision16"),
        str(V / "tools/review16"),
        os.environ["TORCHPATH"],
    ]
    with (O / "compare.log").open("x") as log:
        subprocess.Popen(
            [os.environ["TORCHPY"], "-Bu", str(BASE / "paired21.py")],
            env=dict(
                os.environ, PYTHONPATH=os.pathsep.join(paths), CUDA_VISIBLE_DEVICES=""
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def run():
    guard()
    assert (
        rd(D / "tests.json")["zip_sha256"]
        == plan16.bundle()[0]
        == rd(APP)["files"]["kaggle.zip"]
    )
    record(
        DIR,
        dict(
            tests=sha(O / "tests.json"),
            manifest=sha(PLAN),
            release=sha(APP),
            prior=sha(K / "run.json"),
        ),
    )
    while not (EXT / "verified.json").exists():
        ready()
        assert not (EXT / "error.json").exists() and not (DIR / "STOP").exists()
        if (K / "terminal.json").exists():
            assert rd(K / "terminal.json")["state"] == "complete"
        count = update()
        notice(
            f"{K.name} 기존 한 세션만 감시 중. 회수·공통 재채점 뒤 후속 제출. 검증 {count}/102건. 노트북 배정은 제외합니다."
        )
        time.sleep(35)
    handoff()
    install()
    for original in rd(PLAN):
        jobs = reserve(original)
        name = public_name(original)
        notice(f"{name} {len(jobs)}건 배정. 공통 재채점 완료 {update()}/102건.")
        queue16.run_one(name)
        finish(original, jobs)
        if original == CHECK:
            compare()
    while (count := update()) != 102:
        ready()
        notice(f"Kaggle 검산 완료. 노트북 포함 {count}/102건 회수·검산.")
        time.sleep(60)
    dump(
        O / "complete.json",
        dict(at=now(), count=102, independent=False, proof=sha(O / "progress.json")),
    )
    notice("102건 검증셋 재채점 완료. 독립 시험 전입니다.")


if __name__ == "__main__":
    assert __debug__
    with (O / "kg-single.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            frames = [
                (x.name, x.lineno) for x in traceback.extract_tb(exc.__traceback__)
            ]
            dump(
                O / "kg-issue.json",
                dict(at=now(), kind=type(exc).__name__, frames=frames),
            )
            notice(
                f"후속 제출 정지 · {type(exc).__name__} 확인 필요. 자동 재전송 금지."
            )
            raise SystemExit(1)
