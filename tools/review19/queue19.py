"""Take over only between sessions. Keep the existing lease and all v16 verification checks."""

import os
import subprocess
import sys
import time
import shutil
from dispatch19 import check, install
from schedule19 import OUT, PREVIOUS, R, B, CHECK, HERE, inventory, code
from context import V, now, dump, rd, sha, record, table
from gate16 import read_scores
from local16 import D
from queue16 import run_one
from plan16 import bundle
from hold16 import verify_hold

NOTICE = V / "out/status00-!00001queue19.md"


def handoff():
    active = R / PREVIOUS[-1]
    hold = rd(OUT / "hold.json")
    marker = D / "STOP"
    assert hold["wave"] == active.name
    assert marker.read_text() == "superseded19-next-only " + sha(active / "run.json")
    assert (sha(marker), marker.stat().st_ino, marker.stat().st_mtime_ns) == (
        hold["sha"],
        hold["ino"],
        hold["mtime"],
    )
    assert rd(B / "resume-issue.json")["kind"] == "InterruptedError"
    assert not any(
        (p / "STOP").exists() for p in (active, R, R.parent / "review9", OUT, B)
    )
    for name in PREVIOUS:
        f = R / name
        assert (
            rd(f / "terminal.json")["state"] == "complete"
            and rd(f / "closed.json")["restored"]
        )
        assert len(read_scores(name)) == 4 and rd(f / "verified.json")["count"] == 4
    assert not (OUT / "superseded.next").exists()
    verify_hold()
    check()
    marker.rename(OUT / "superseded.next")
    dump(
        OUT / "handoff.json",
        dict(
            at=now(),
            last=active.name,
            verified=sha(active / "verified.json"),
            disposition="16b ended between sessions",
            note=sha(B / "resume-issue.json"),
        ),
    )


def update():
    full, _ = inventory()
    ids = {s["id"] for s in full}
    results = []
    for name in [*PREVIOUS, *rd(OUT / "manifest.json")]:
        if name == CHECK or not (R / name / "verified.json").exists():
            continue
        for r in read_scores(name):
            assert r["id"] in ids and int(r["updates"]) == 8000
            ids.remove(r["id"])
            results.append(dict(wave=name, **r))
    table(OUT / "validation.csv", results)
    completed = [
        e
        for e in sorted({s["ex"] for s in full})
        if not any(s["id"] in ids and s["ex"] == e for s in full)
    ]
    note = f"### 19차 검증 회수 {len(results)}/102건\n- 적용 모델 전체를 회수한 예제 {', '.join(completed) or '없음'}. 독립 시험 전. {now()}\n"
    if (R / CHECK / "verified.json").exists():
        diagnostic = read_scores(CHECK)
        assert len(diagnostic) == 6
        note += (
            "- 800회 진단을 완료했다. 2 ms 검증 상대 L2(%)는 "
            + ", ".join(
                f"{r['ex']} {r['model']} {float(r['case_pct']):.3f}" for r in diagnostic
            )
            + ". FIG는 설계 벡터를 제외한 대조군이다.\n"
        )
    NOTICE.write_text(note)
    dump(
        OUT / "progress.json",
        dict(
            at=now(),
            verified=len(results),
            remaining=len(ids),
            complete_examples=completed,
            sha=sha(OUT / "validation.csv"),
        ),
    )
    return len(ids)


def main():
    assert __debug__ and sys.argv[1:] == ["continue"]
    check()
    assert rd(D / "tests.json")["zip_sha256"] == bundle()[0]
    q = rd(OUT / "manifest.json")
    record(
        OUT,
        dict(
            test=sha(OUT / "tested.json"),
            schedule=sha(OUT / "manifest.json"),
            code=code(),
        ),
    )
    while not (B / "resume-issue.json").exists():
        if (OUT / "STOP").exists():
            raise InterruptedError("Local hold")
        time.sleep(10)
    handoff()
    install()
    update()
    for name in q:
        check()
        if shutil.disk_usage(V).free < 8 * 2**30:
            raise RuntimeError("Insufficient space for receiving a session")
        run_one(name)
        update()
        if name == CHECK:
            paths = [
                str(HERE),
                str(V / "tools/decision16"),
                str(V / "tools/review16"),
                os.environ["TORCHPATH"],
            ]
            with (OUT / "compare.log").open("x") as log:
                subprocess.Popen(
                    [os.environ["TORCHPY"], "-Bu", str(HERE / "compare19.py")],
                    env=dict(
                        os.environ,
                        PYTHONPATH=os.pathsep.join(paths),
                        CUDA_VISIBLE_DEVICES="",
                    ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
    assert update() == 0
    dump(
        OUT / "complete.json",
        dict(at=now(), count=102, independent=False, proof=sha(OUT / "progress.json")),
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        dump(
            OUT / "issue.json",
            dict(at=now(), kind=type(exc).__name__, note="no automatic retry"),
        )
        NOTICE.write_text(
            f"### 19차 다음 제출 정지\n- {type(exc).__name__} 확인 필요. 자동 재전송 금지. {now()}\n"
        )
        raise
