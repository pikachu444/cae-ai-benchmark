"""One successor for *future* admissions only. No interruption or repeat of submitted jobs."""

import os
import subprocess
import sys
import time
from statistics import mean

from admission import batches, code, install
from compare import DIR, POLICY, B
from decide import EDGE, candidates, decision, expansion_jobs
from gate16 import EX, NEMO, PILOT, SEARCH, D, R
from plan16 import bundle, current_code
from queue16 import MARK, STATUS, active, run_one, status

from context import V, dump, now, rd, record, sha, table


def wait_for_receipt():
    root = R / SEARCH
    old = rd(D / "queue.json")
    assert old["wave"] == SEARCH and old["stage"] == "dispatch"
    assert not (root / "terminal.json").exists()
    active()
    # Only after Kaggle terminates. D/STOP is the between-batch admission flag
    # checked in queue16.active(). The kernel checks R/STOP and its own folder/STOP.
    while not (root / "terminal.json").exists():
        if (D / "issue.json").exists():
            raise RuntimeError("Inspect existing queue")
        time.sleep(1)
    assert rd(root / "terminal.json")["state"] == "complete"
    active()
    future = D / "STOP"
    marker = "superseded-policy-only " + sha(POLICY) + " " + sha(root / "terminal.json")
    with future.open("x") as f:
        f.write(marker)
    original = future.stat()
    # The original process continues its original download, verification and scoring.
    while not (D / "issue.json").exists():
        time.sleep(2)
    time.sleep(1)
    issue = rd(D / "issue.json")
    assert issue["kind"] == "InterruptedError"
    assert rd(root / "verified.json")["count"] == 30
    assert rd(root / "closed.json")["restored"]
    assert rd(D / "released.json")["basis"][SEARCH] == sha(root / "verified.json")
    assert not list(R.glob("cae-v16-*-*/attempt.json"))
    assert not (B / "STOP").exists()
    assert future.read_text() == marker
    latest = future.stat()
    for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"):
        assert getattr(latest, key) == getattr(original, key)
    assert not any((p / "STOP").exists() for p in (R, R.parent / "review9", root))
    # Preserve the superseded plan and the intentional hold for audit. No other
    # operator STOP can be cleared or consumed by this handoff.
    target = B / "superseded"
    target.mkdir(exist_ok=False)
    for p in (D / "released.json", D / "issue.json", MARK, future):
        p.rename(target / p.name)
    active()
    dump(
        B / "handoff.json",
        dict(
            at=now(),
            previous=sha(target / "released.json"),
            disposition="old decision never dispatched",
            old_policy_hold=sha(target / "STOP"),
            receipt=sha(root / "verified.json"),
            policy=sha(POLICY),
        ),
    )
    MARK.write_text(
        "### 16차 관문 정정\n- 세 학습률의 45건을 검산했습니다. 16b 규칙에 따라 최솟값이 경계에 있는 모델만 한 단계 더 확인합니다.\n"
    )


def replay(name):
    # Only Oracle CPU inference at the historical cadence. No optimization.
    return subprocess.Popen(
        [os.environ["TORCHPY"], "-Bu", str(DIR / "native.py"), name],
        env=dict(
            os.environ,
            PYTHONPATH=str(V / "tools/review16") + os.pathsep + os.environ["TORCHPATH"],
            CUDA_VISIBLE_DEVICES="",
        ),
        cwd=V,
    )


def update_table(outcomes):
    def form(value):
        return "기록 없음" if value is None else f"{value:.3f}"

    lines = [
        "### 16b 선정 결과 · 검증 설계만 사용",
        "- 앞뒤 평균은 동일 학습률·800회·동일 시점입니다. 직접형은 0.5 ms, MGN-AR은 2 ms입니다. 예제별 열은 공통 2 ms입니다.",
        "|모델|LR|기존 평균|입력 통일 평균|E03|E07|E10|본실행|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for model, o in outcomes.items():
        group = [
            model,
            str(o["rate"]),
            form(o["old_avg"]),
            form(o["new_avg"]),
            *[form(o["scores"][e]) for e in EX],
            o["reason"],
        ]
        lines.append("|" + "|".join(group) + "|")
    MARK.write_text("\n".join(lines) + "\n")


def run():
    assert __debug__ and sys.argv[1:] == ["continue"]
    assert rd(D / "tests.json")["code"] == current_code()
    assert rd(D / "tests.json")["zip_sha256"] == bundle()[0]
    verification = rd(B / "tested.json")
    assert verification["pass"] and verification["code"] == code()
    record(
        B / "controller",
        dict(
            revision=code(),
            tests=sha(B / "tested.json"),
            first=sha(R / PILOT / "verified.json"),
        ),
    )
    wait_for_receipt()
    install()
    selected, _, _ = candidates(False)
    jobs = expansion_jobs()
    dump(
        B / "first.json",
        dict(at=now(), rates=selected, extension=jobs, policy=sha(POLICY)),
    )
    # Start the native-cadence replay using the three-point winner while the only
    # permitted boundary extension is running. Reuse identical, verified CPU results.
    pending = replay("first.json")
    if jobs:
        run_one(EDGE)
    status("16b", "paired_controls")
    if pending.wait():
        raise RuntimeError("initial frame replay")
    selected, grid, _ = candidates(True)
    dump(B / "selected.json", dict(at=now(), rates=selected, policy=sha(POLICY)))
    if replay("selected.json").wait():
        raise RuntimeError("final frame replay")
    outcomes = decision()
    groups = batches(outcomes)
    count = sum(len(q["jobs"]) for q in groups)
    table(
        B / "grid.csv",
        [
            dict(
                model=m, rate=lr, **v, avg=mean(v.values()), selected=selected[m] == lr
            )
            for m in NEMO
            for lr, v in sorted(grid[m].items())
        ],
    )
    dump(
        B / "released.json",
        dict(
            at=now(),
            policy=sha(POLICY),
            selection=outcomes,
            basis={
                k: sha(R / k / "verified.json")
                for k in [PILOT, SEARCH, EDGE]
                if (R / k / "verified.json").exists()
            },
            count=count,
            held=102 - count,
            jobs=groups,
        ),
    )
    update_table(outcomes)
    for group in groups:
        run_one(group["wave"])
    status("v16b", "released_work_complete", count=count, held=102 - count)


if __name__ == "__main__":
    try:
        run()
    except BaseException as e:
        dump(
            B / "issue.json",
            dict(
                at=now(),
                kind=type(e).__name__,
                note="Check receipts. No automatic retry.",
            ),
        )
        STATUS.write_text(
            f"### 16b 제출 보류\n- {type(e).__name__} 확인 필요. 자동 재제출 없음. {now()}\n"
        )
        raise
