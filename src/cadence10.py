"""Oracle KST snapshots. The existing STATUS publisher is the sole Drive writer."""

from context import V, rd, dump, rows, sha, now, commit
from roster10 import R, P, LR, WAVES, slug
import datetime as dt
import sys
import json
import subprocess
from timing10 import starts, estimate, date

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
    first = R / slug("bend")
    if (first / "before.json").exists():
        seen = starts(first)
        first_updates = [v for k, v in seen.items() if k.startswith("slot")]
        if first_updates:
            lines.append(
                f"- 본실행 최초 갱신 확인 {min(first_updates):%m/%d %H:%M:%S} KST."
            )
            forecast = estimate(
                rd(R / "roster.json"),
                rd(first / "before.json"),
                seen.get("queued", min(first_updates)),
            )
            end = date(forecast["estimated_end"])
            lines.append(
                f"- 최초 일정 추정은 {end:%m/%d} KST입니다. 두 GPU 병렬 세션 {forecast['session_h']:.1f}시간과 주간 갱신을 반영했습니다. 데이터 대기·실패·자원 지연은 제외했습니다."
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
            launch = date(rd(f / "run.json")["start"])
            notes.append(
                f"- 세션 {f.name} {label}. 제출 절차 시작 {launch:%m/%d %H:%M:%S} KST. 아래 진행값은 회수 검산 전입니다."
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
        spec = rd(f.parent / "run.json")["config"]["spec"]
        lines.append(
            f"- MGN-AR CPU {spec['ex']} 검증 {r['cases']}건, {spec['updates']}회 LR {spec['rate']:.3g}. 정답 이력 1단계 {r['one']['rel_pct']:.3f}%, 2 ms 연속 전개 {r['roll']['rel_pct']:.3f}%."
        )
    pc = B / "logs/consume_val10.log"
    if pc.exists() and not (B / "run/dispatch10/relay/run.json").exists():
        lines.append(
            "- 연구2 01·02 검증 16건은 노트북 메모리 확인 대기. 학습용 FE 64건은 종료했습니다."
        )
    count = len(list((B / "out/field10").glob("G*.json")))
    datasets = [
        p.parent.name for p in sorted((R / "datasets").glob("*/confirmed.json"))
    ]
    lines.append(
        f"- 연구2 01·02 학습·검증 절점 변위 회수 {count}/80건. 추가로 비공개 검증한 입력 묶음 {', '.join(datasets) or '준비 중'}."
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
