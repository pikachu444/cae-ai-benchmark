"""Appendix E. One CPU-only completion check triggered by the existing diagnostic's exit.
No polling loop, no training, submission, restart or test-split access.
"""

import os
import sys
import select
from model_deps import root as model_root
from context import V, P, sha, rd, record, table, dump, now

ROOT = V / "out/review6"
PAIRED = ROOT / "paired"
DEST = ROOT / "comparison"
STATUS = V / "out/status41.md"


def write_status(lines):
    """Appendix E. Place the validation summary into the existing local status feed."""
    temporary = STATUS.with_suffix(".partial")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(STATUS)


def summarize(results):
    """Appendix E. A negative signed paired difference favors the five-term condition."""
    lines = [
        "### 동일 예산 대조 검산 완료 · 검증 전용",
        "1,600회, lite-5M, 시드 41. 차이는 5항에서 3항을 뺀 값이며 95% 구간은 검증 설계 단위입니다.",
        "",
        "|예제|검증 건수|지표|3항|5항|차이 [95% 구간]|",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in results:
        metric = "상대 L2 %, 차이 %p" if row["metric"] == "relative_pct" else "변위 RMSE mm"
        lines.append(
            f"|{row['example']}|{row['n']}|{metric}|{row['three']:.5g}|{row['five']:.5g}|"
            f"{row['delta']:+.5g} [{row['lo']:+.5g}, {row['hi']:+.5g}]|"
        )
    return lines + [
        "",
        "- 단일 시드 검증으로 본학습과 독립 시험은 계속 보류합니다. 근거는 Phase01/v2/out/review6/comparison/paired.csv입니다.",
    ]


def main(pid):
    """Table 6. Pin the exact process and consume only its completed validation receipts."""
    descriptor = os.pidfd_open(pid)
    if b"src/review6_probe.py" not in P(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00"):
        raise ValueError("unexpected process")
    sources = [V / "src/review6_verify.py", *sorted((model_root("crashtral") / "armadillo").glob("*.py"))]
    expected = {file.name: sha(file) for file in sources}
    cfg = rd(PAIRED / "run.json")["config"]["resolved"]
    manifest = dict(paired=sha(PAIRED / "run.json"), pid=pid, bootstrap=10000, seed=41, sources=expected)
    record(DEST, manifest)
    print(now(), "waiting on existing CPU diagnostic", pid, flush=True)
    try:
        select.select([descriptor], [], [])
        os.close(descriptor)
        if not (PAIRED / "complete.json").exists():
            raise RuntimeError("diagnostic did not finish")
        if (
            any(sha(file) != expected[file.name] for file in sources)
            or sha(PAIRED / "run.json") != manifest["paired"]
        ):
            raise RuntimeError("verification source or experiment changed")
        from review6_verify import verify

        complete = rd(PAIRED / "complete.json")
        results = []
        for example in cfg["audit"]["examples"]:
            final = [row for row in complete[example] if row["step"] == 1600]
            assert len(final) == 2
            measurements = verify(example, cfg, True)
            for measurement in measurements:
                for row in final:
                    assert row["n"] == measurement["n"]
                    assert abs(row[measurement["metric"]] - measurement[row["arm"]]) < 1e-9
            results.extend(measurements)
        table(DEST / "paired.csv", results)
        dump(
            DEST / "checked.json",
            dict(end=now(), validation=sha(PAIRED / "complete.json"), results=sha(DEST / "paired.csv")),
        )
        write_status(summarize(results))
    except BaseException:
        write_status(
            [
                "- 동일 예산 대조 종료 검산 보류. 원인을 logs/review6-finish.log에서 확인하세요. 자동 재시작은 없습니다."
            ]
        )
        raise


if __name__ == "__main__":
    main(int(sys.argv[1]))
