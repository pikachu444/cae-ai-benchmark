"""One-shot leader override. Signal exactly the named process only after all 400-step CSVs commit."""

import os, select, signal, time
from context import V, P, rd, rows, record, now, dump, sha

ROOT = V / "out/review6"
PAIR = ROOT / "paired"
DEST = ROOT / "stop400"
PID = 2029564
FOLLOW = 2036296
EXAMPLES = ("E03", "E04", "E08")


def pidfd(pid, required):
    descriptor = os.pidfd_open(pid)
    process = P(f"/proc/{pid}")
    if process.joinpath("cwd").resolve() != V or required not in process.joinpath(
        "cmdline"
    ).read_bytes().split(b"\0"):
        raise RuntimeError("unexpected process identity")
    return descriptor


def ready():
    for name in EXAMPLES:
        directory = PAIR / name
        if not all(
            (directory / file).is_file() for file in ("last.pt", "val_400.csv", "validation.csv")
        ):
            return False
    for name in EXAMPLES:
        directory = PAIR / name
        ids = set(rd(ROOT / "input" / (name + ".json"))["val"])
        cases = rows(directory / "val_400.csv")
        targets = {(case, arm) for case in ids for arm in ("three", "five")}
        if len(cases) != len(targets) or {(row["case"], row["arm"]) for row in cases} != targets:
            return False
        summary = rows(directory / "validation.csv")
        if {row["arm"] for row in summary if int(row["step"]) == 400} != {"three", "five"}:
            return False
    return True


def main():
    worker = pidfd(PID, b"src/review6_probe.py")
    previous = pidfd(FOLLOW, b"src/review6_finish.py")
    record(
        DEST,
        dict(
            target=PID,
            previous_finalizer=FOLLOW,
            paired_sha=sha(PAIR / "run.json"),
            step=400,
            signal="SIGINT",
        ),
    )
    print(now(), "waiting for all three val_400.csv and validation.csv commits", flush=True)
    while not ready():
        if select.select([worker], [], [], 0.05)[0]:
            raise RuntimeError("probe exited before CSVs")
    trigger = now()
    signal.pidfd_send_signal(worker, signal.SIGINT)
    print(trigger, "all 44 pairs recorded, SIGINT sent", flush=True)
    if not select.select([worker], [], [], 90)[0]:
        raise RuntimeError("probe has not exited")
    select.select([previous], [], [], 30)
    evidence = {
        name: dict(
            updates=len((PAIR / name / "paired.jsonl").read_text().splitlines()),
            val_sha=sha(PAIR / name / "val_400.csv"),
            summary_sha=sha(PAIR / name / "validation.csv"),
        )
        for name in EXAMPLES
    }
    dump(DEST / "stopped.json", dict(trigger=trigger, exited=now(), proof=evidence))
    for num in [40, 41]:
        path = V / f"out/status{num}.md"
        if path.exists():
            (DEST / path.name).write_bytes(path.read_bytes())
    (V / "out/status40.md").write_text(
        "### 리더 결정으로 400회 검증 후 종료\n- E03·E04·E08 3항·5항 44쌍 검증 CSV 저장 후 CPU 대조를 종료했습니다. 1,600회 완료 표시는 적용하지 않습니다.\n"
    )
    (V / "out/status41.md").write_text("- 400회 결과를 검산 중입니다. 본학습은 보류합니다.\n")
    print(now(), evidence, flush=True)


if __name__ == "__main__":
    main()
