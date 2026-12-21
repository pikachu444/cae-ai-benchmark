"""Oracle KST snapshots. The existing STATUS publisher is the sole Drive writer."""

from context import V, rd, dump, rows, sha, now, commit
from roster10 import R, P, LR, WAVES, slug
import datetime as dt
import sys
import json
import subprocess

B = V.parents[1] / "Phase02/geometry_v2"
kst = dt.timezone(dt.timedelta(hours=9))


def status():
    stamp = dt.datetime.now(kst)
    lines = [f"### 10차 정시 점검 · {stamp:%Y-%m-%d %H:%M} KST"]
    if LR.exists():
        rates = rd(LR)["selected"]
        lines.append(
            "- 선정 LR "
            + " · ".join(
                f"{n} {d['rate']:.3g}" + (" (범위 끝)" if d["edge"] else "")
                for n, d in rates.items()
            )
        )
    runs = 0
    plateau = 0
    notes = []
    for wave in WAVES:
        f = R / slug(wave)
        if (f / "verified.json").exists():
            proof = rd(f / "verified.json")
            assert sha(f / "validation.csv") == proof["sha"]
            runs += proof["count"]
            plateau += proof["plateau"]
        elif (f / "run.json").exists():
            q = rd(f / "run.json")["config"]["plan"]["slots"]
            state = rd(f / "progress.json") if (f / "progress.json").exists() else {}
            label = (
                rd(f / "terminal.json")["state"]
                if (f / "terminal.json").exists()
                else state.get("state", "pending")
            )
            notes.append(
                f"- 세션 {f.name} {label}. 제출 기록 {rd(f / 'run.json')['start']} UTC. 아래 진행값은 회수 검산 전입니다."
            )
            for i, (idx, step) in state.get("workers", {}).items():
                jobs = q[int(i)]
                t = jobs[idx]["id"] if idx < len(jobs) else "배정 종료"
                notes.append(
                    f"- T4 {i} · {idx}/{len(jobs)}건 종료 보고. 최근 {t} · {step}/8000. 확인 {state['at']} UTC"
                )
    lines.extend(
        [
            f"- 본실행 회수 검산 {runs}/102건, 그중 검증 정체 관측 {plateau}건. 독립 시험은 별도입니다. 본실행은 8,000회 고정이며 이전 9차 보류 문구는 당시 기록입니다.",
            *notes,
        ]
    )
    if (R / "queue.json").exists():
        lines.append("- 본실행 대기열 " + rd(R / "queue.json")["stage"])
    if (R / "issue.json").exists():
        lines.append(
            "- 확인 필요. "
            + rd(R / "issue.json")["name"]
            + " 기록은 out/review10/issue.json에 있습니다."
        )
    if (R / "STOP").exists():
        lines.append("- 운영자 STOP 유지.")
    for f in sorted((R / "ar").glob("*/summary.json")):
        r = rd(f)
        lines.append(
            f"- MGN-AR CPU {f.parent.name} {r['cases']}건. 1단계 {r['one']['rel_pct']:.3f}%, 전개 {r['roll']['rel_pct']:.3f}%."
        )
    pc = B / "logs/consume_val10.log"
    if pc.exists() and not (B / "run/dispatch10/relay/run.json").exists():
        lines.append(
            "- 연구2 01·02 검증 16건은 노트북 메모리 확인 대기. 학습 64건은 종료했습니다."
        )
    try:
        from operator8 import quota

        q = quota()
        lines.append(
            f"- Kaggle 쿼터 잔량 {(q['allowed_s'] - q['used_s']) / 3600:.3f}시간. 예약 {q['reserved_s'] / 3600:.3f}시간."
        )
    except Exception:
        lines.append("- Kaggle 쿼터 조회 보류.")
    text = "\n".join(lines) + "\n"
    target = V / "out/status00-!08timer10.md"
    tmp = target.with_suffix(".partial")
    tmp.write_text(text)
    tmp.replace(target)
    print(text, flush=True)
    dump(
        R / "latest_status.json",
        dict(
            commit=commit(),
            script=sha(__file__),
            policy=sha(P),
            at=now(),
            count=runs,
            fragment=sha(target),
        ),
    )


if __name__ == "__main__":
    status()
