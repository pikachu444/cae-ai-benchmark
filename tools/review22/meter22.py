"""Read-only observers of both schedulers. Publish only verified metrics and labeled live timing."""

import fcntl, time, traceback
from datetime import datetime
from context import V, rd, dump, sha, now, record, table
from forecast22 import laptop
from outlook21 import KST
from register22 import PC, KG, sample, probe_rows
from assign22 import Y, NEW

MARK = V / "out/status00-!0000000022.md"


def update(probes):
    main = sample()
    moment = time.time()
    pc = rd(Y / "pc.json")
    data = laptop(moment, main, probes, pc)
    table(Y / "pc-timing.csv", data["observations"])
    table(Y / "pc-projection.csv", data["planned"])
    dump(
        Y / "pc-estimate.json",
        dict(
            at=now(),
            service_h=data["hours"],
            eta=data["eta"],
            overhead=data["overhead_s_step"],
        ),
    )
    pc_done = sum(s["machine"] == PC for s in main)
    kg_done = sum(s["machine"] == KG for s in main)
    text = [
        "### 22차 · 기계별 학습 시간과 배정",
        f"- {datetime.now(KST):%m/%d %H:%M} KST. 본실행 검증장 재채점 {len(main)}/102건. 노트북 {pc_done}/39건, Kaggle {kg_done}/63건. 800회 진단은 별도입니다.",
        "- Transolver → MGN → Crashtral lite-5M 순서로 각 13건을 노트북에 예약했습니다. 입장 시 측정 최대 상주량보다 0.5 GB 이상 더 필요합니다. 시간 비교는 같은 기계·예제·갱신 수로 한정합니다.",
        "- 12월 22일 11시 49분 제출한 Kaggle 세션은 14시 09분 기준 2시간 20분 대기했습니다. 당시 쿼터 예약과 사용 증가 모두 0초였습니다. 내부 배정 지연 사유는 확인되지 않았습니다.",
        "- 작업별 총시간은 실제 시작부터 계산합니다. 노트북의 실행 시간에는 메모리 정지·복구, 검증, 체크포인트 저장이 들어갑니다. 아래 수치는 검증셋 결과입니다.",
    ]
    if "job" in pc and pc.get("state", {}).get("step"):
        k = pc["job"]["spec"]["id"]
        seen = next(r for r in data["observations"] if r["id"] == k)
        text.append(
            f"- 노트북 {seen['model']} {seen['ex']} · {int(seen['updates']):,}회 기준 계산 {float(seen['compute_s_step']):.4f}초/회, 총시간 {float(seen['wall_s_step']):.4f}초/회, 메모리 정지 {seen['ram_stops']}회."
        )
    if pc.get("error"):
        text.append("- 노트북 후속 확인이 필요합니다. " + pc["message"])
    if pc_done < 39:
        text.append(
            f"- 노트북 미완료분 예상 {data['hours']:.1f}시간. 추가 입장 대기가 없다면 {data['eta'][:16].replace('T', ' ')} KST까지입니다. 미실측 예제는 학습 메시 크기로 보정한 추정치입니다."
        )
    for r in [v for v in main if v["machine"] == PC][-3:]:
        text.append(
            f"- {r['model']} {r['ex']} · 검증 상대 L2 {float(r['case_pct']):.3f}%, RMSE {float(r['case_mm']):.3f} mm, 총 {r['wall_s'] / 60:.2f}분. {r['convergence']}"
        )
    tmp = MARK.with_suffix(".tmp")
    tmp.write_text("\n".join(text) + "\n")
    tmp.replace(MARK)
    return len(main)


def main():
    with (Y / "meter.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record(
            Y / "meter",
            dict(
                assignment=sha(Y / "split.json"),
                manifest=sha(NEW),
                source_data=sha(Y / "mesh/sizes.json"),
            ),
        )
        probes = probe_rows()
        while not (Y / "meter/STOP").exists():
            try:
                total = update(probes)
                if total == 102:
                    return
            except Exception as e:
                traceback.print_exc()
                dump(Y / "meter/warning.json", dict(at=now(), kind=type(e).__name__))
            time.sleep(25)


if __name__ == "__main__":
    main()
