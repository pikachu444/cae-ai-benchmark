"""Generate a reproducible, offline Markdown supplement and separate private CSVs."""

import argparse, csv, hashlib, json, subprocess
from pathlib import Path
from datetime import datetime, timedelta, timezone
from budget23 import proposal
from curves23 import (
    BASES,
    LABEL,
    SOURCES,
    V,
    REG,
    raw,
    archived,
    baseline,
    current,
    require,
)

DOC = V / "docs/REVIEW23.md"
OUT = V / "out/review23"


def baseline_columns(row, suffix=""):
    return "|".join(f"{row[k + suffix]:.{4 if suffix else 3}f}" for k in BASES)


def finish_counts(rows):
    return tuple(sum(r[k] > 5.0 for r in rows) for k in ("drop2000", "drop1000"))


def table(lines, group):
    lines.extend(
        [
            "|예제|모델|장비|6천|7천|8천|0 예측|학습 평균|학습 절점별 평균|2천 회 감소율|1천 회 감소율|",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in group:
        device = "3060" if r["machine"] == "RTX3060" else "T4"
        lines.append(
            f"|{r['ex']}|{LABEL[r['model']]}|{device}|{r['v6000']:.3f}|{r['v7000']:.3f}|{r['v8000']:.3f}|{baseline_columns(r)}|{r['drop2000']:+.2f}%|{r['drop1000']:+.2f}%|"
        )
    lines.extend(
        [
            "",
            "같은 검증 설계에서 계산한 변위 RMSE의 케이스 평균도 아래에 병기한다. 단위는 mm다.",
            "",
            "|예제|모델|8천 회|0 예측|학습 평균|학습 절점별 평균|기록된 종료 상태|",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in group:
        status = {
            "no_plateau_at_N": "미수렴",
            "plateau_observed": "평탄화 관측",
            "insufficient_history": "관측 부족",
        }[r["convergence"]]
        lines.append(
            f"|{r['ex']}|{LABEL[r['model']]}|{r['common_mm']:.4f}|{baseline_columns(r, '_mm')}|{status}|"
        )


def notes(cur, old, b):
    n2, n1 = finish_counts(cur)
    latest = max(datetime.fromisoformat(v["verified_at"]) for v in cur).astimezone(
        timezone(timedelta(hours=9))
    )
    e9 = {v["model"]: v for v in cur if v["ex"] == "E09"}
    delta = [e9[m]["v8000"] - e9[m]["v7800"] for m in ("meshgraphnet", "transolver")]
    a2, a1 = finish_counts(old)
    e = next(x for x in cur if x["ex"] == "E01" and x["model"] == "transolver")
    _, cases, _ = baseline("E01")
    over = [
        sum(float(x["relative_pct"]) > 100 for x in cases[k].values())
        for k in BASES[1:]
    ]
    lines = [
        "# 23차 · 변위 기준선과 학습 종료 구간 분석",
        "",
        f"마지막 검산 시각은 {latest:%Y년 %m월 %d일 %H시 %M분 %S초} KST다. 현재 프로토콜에서 8,000회 학습과 검증 예측장 회수를 마친 {len(cur)}건을 분석했다. 2,000회 구간의 감소율이 5%를 넘은 실행은 {n2}건, 1,000회 구간은 {n1}건이다. 입력이 불균형했던 이전 49건은 부록에 분리했다. 모두 검증셋 기록이며 독립 시험 결과로 쓰지 않는다.",
        "",
        "## 현재 프로토콜의 검증 결과",
        "",
        "첫 표의 오차는 각 설계에서 변위 상대 L2를 계산한 뒤 설계별로 같은 가중치를 둔 평균(%)이다. 동적 해석은 초기 상태를 제외하고 2 ms 간격으로 변형체 절점만 집계했다. 설계 하나의 분자와 분모는 각각 전체 평가 시점·절점·방향의 오차 벡터와 정답 벡터의 L2 노름이다.",
        "",
        "6천·7천·8천 열은 해당 갱신 시점의 저장값이다. 감소율은 100 × (시작 오차 − 8천 회 오차) / 시작 오차다. 두 구간은 각각 6천 회와 7천 회에서 시작한다. 양수는 개선, 음수는 악화다. 5% 기준은 예산 검토용으로만 사용한다. 평탄화 판정은 원래 실행 기록을 유지했다.",
        "",
    ]
    for track, title in [
        ("p1_dynamic", "연구 1 동적 충돌"),
        ("p1_static", "연구 1 정적 구조"),
        ("p2_collision", "연구 2 동적 충돌"),
        ("p2_phone", "연구 2 정적 구조"),
    ]:
        grp = [r for r in cur if r["track"] == track]
        if grp:
            lines.extend(["### " + title, ""])
            table(lines, grp)
            lines.append("")
    require(
        all(
            r["track"] in {"p1_dynamic", "p1_static", "p2_collision", "p2_phone"}
            for r in cur
        ),
        "unknown track",
    )
    lines.extend(
        [
            "## E01 기준선 해석",
            "",
            f"E01의 학습 {e['train']}개와 검증 {e['cases']}개 설계 중 검증 {e['exact']}개 모두에 연결 구조가 일치하는 학습 설계가 있다. 세 기준선은 모델과 같은 검증 설계, 시점, 마스크와 지표를 사용했다.",
            "",
            "- 0 예측은 모든 변위 성분을 0으로 놓는다.",
            "- 학습 평균은 각 시각의 학습 설계 전체에서 변형체 절점 변위 벡터를 평균해 모든 절점에 적용한다.",
            "- 학습 절점별 평균은 같은 연결 구조의 학습 설계에서 시각과 절점에 맞춰 변위 벡터를 평균한다.",
            "",
            f"학습 평균이 0 예측보다 나쁜 설계는 {over[0]}/{e['cases']}개, 학습 절점별 평균은 {over[1]}/{e['cases']}개였다. 상대 L2는 정답 변위의 크기가 작은 설계에서 크게 증가할 수 있다. 예를 들어 E01_0046의 0 예측, 학습 평균, 학습 절점별 평균은 각각 100%, {float(cases['train_mean']['E01_0046']['relative_pct']):.2f}%, {float(cases['matched_mean']['E01_0046']['relative_pct']):.2f}%다. 절대 RMSE 평균이 더 작아도 상대 L2 평균은 100%를 넘을 수 있다.",
            "",
            "E03은 같은 연결 구조로 평균을 구하는 데 쓰이는 학습 설계가 검증 케이스당 1~5개로 적다. 이 기준선은 참고용이다. 대응하는 연결 구조가 없는 다른 예제에서는 기존 점수표의 부품별 최근접 절점 대응 방식을 유지한다.",
            "",
            "## E09 예산 점검 제안",
            "",
            "23차 검토 시점에 마지막 2,000회 감소율이 5%를 넘은 사례는 E03의 Transolver, E09의 MGN과 Transolver다. E03은 한 모델만 회수됐고, E09는 서로 다른 두 모델에서 같은 신호가 관측돼 E09를 우선한다.",
            "",
            f"동적 E09에서 MGN과 Transolver가 모두 마지막 2,000회에 5%를 넘었지만 마지막 1,000회 개선은 둔화했다. 7,800회에서 8,000회까지 두 모델의 오차는 각각 {delta[0]:+.3f}%p, {delta[1]:+.3f}%p 변했다. 예산을 두 배로 늘려도 오차 감소가 보장되지는 않는다. 현 표본으로 전 모델의 학습량이 부족하다고 결론 내릴 수 없다. E09의 7종이 모두 회수되면 같은 검증 곡선 기준으로 재확인한 뒤, 필요할 경우 이 예제 하나에서만 16,000회 비교를 제안한다. 정적 E9와 구분한다.",
            "",
            "일곱 모델을 시드 41, 배치 1, 기존 모델별 학습률과 분할로 처음부터 한 번씩 학습하는 안이다. 16,000회 예산으로 스케줄을 맞추고 200회마다 검증한다. 기존 8,000회 실행을 그대로 보존한다. 16,000회 실행의 중간 8,000회는 스케줄이 달라 기존 최종값을 대신하지 않는다. 두 고정 예산의 최종값을 같은 검증 설계와 세 기준선으로 비교하며 독립 시험은 선택에 사용하지 않는다. 제출·예약·학습은 하지 않았다.",
            "",
            "|모델|시간 추정에 사용한 T4 기록|16,000회 GPU·h|",
            "|---|---|---:|",
        ]
    )
    for m, h in b["hours"].items():
        basis = (
            "E09 현행 8천 회"
            if "E09" in b["raw"][m]
            else (
                "E03·E07 구버전 8천 회 시간만 사용"
                if m.startswith("lite-")
                else "E03·E07 선정 LR 800회"
            )
        )
        lines.append(f"|{LABEL[m]}|{basis}|{h:.2f}|")
    lines.extend(
        [
            "",
            f"신규 7건의 계산·검증 예상 합계는 **{b['total']:.2f} GPU·h**다. T4 두 장에 긴 작업부터 나누면 약 {max(b['slots']):.2f}시간이 걸린다. 각 모델의 측정 갱신당 시간 × 16,000과 검증 한 번당 시간 × 80을 더했다. E09 실측이 없는 다섯 모델은 E03·E07 추정치의 평균을 썼다. 두 참조 중 모델별로 작은 값 또는 큰 값만 고르면 합계 {b['lower']:.2f}~{b['upper']:.2f} GPU·h다. 이는 민감도 범위다. 특히 구버전 Crashtral은 입력과 검증 간격이 달랐으며 MGN-AR은 시각 입력 보완 전이다. 장비 대기·초기화·저장·회수는 제외했다. 실제 제안 검토 시 E09의 전 모델 기록으로 다시 산정한다.",
            "",
            "## 부록 · 입력 조건 수정 전 49건의 종료 구간 진단",
            "",
            f"입력 비대칭으로 비교 인용이 금지된 실행들이다. 현재 102건의 집계·순위·예산 결정에서 제외했다. 원래 검증 곡선으로 계산한 감소율이 5%를 넘은 실행은 2,000회 구간 {a2}/49건, 1,000회 구간 {a1}/49건이었다.",
            "",
            "감소율은 MGN-AR의 경우 2 ms, 다른 모델은 0.5 ms인 원래 검증 곡선의 양 끝점만 사용했다. 표 오른쪽의 최종 오차와 세 기준선은 당시 별도로 저장한 공통 2 ms 채점값이다. 0.5 ms 곡선의 끝을 이 값으로 교체하지 않았다. 2 ms 최종 오차에서 왼쪽 감소율을 역산할 수 없다.",
            "",
            "|예제|모델|곡선 간격 ms|2천 회 감소율|1천 회 감소율|2 ms 최종 L2 %|0 예측|학습 평균|학습 절점별 평균|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in old:
        lines.append(
            f"|{r['ex']}|{LABEL[r['model']]}|{r['curve_ms']}|{r['drop2000']:+.2f}%|{r['drop1000']:+.2f}%|{r['common_pct']:.3f}|{baseline_columns(r)}|"
        )
    lines.extend(
        [
            "",
            "## 이후 보고 기준",
            "",
            "한 예제의 7종 모두 완료, 실행 실패, Kaggle 대기 세션의 실제 실행 시작을 보고 시점으로 삼는다. 모델 결과를 보고할 때는 같은 검증셋과 지표의 0 예측·학습 평균·학습 절점별 평균을 나란히 둔다. 이번 분석으로 실행기와 기존 감시기 설정은 변경하지 않았다.",
            "",
            "## 근거와 재현",
            "",
            "Oracle의 Phase01/v2 경로에서 아래 명령은 기존 JSON·CSV만 읽는다. 학습, 예측장 재채점, 큐 변경을 하지 않는다. 각 실행의 저장된 40개 검증 시점과 케이스 구성, 기존 채점 내역의 해시를 대조한다.",
            "",
            "```bash",
            "python3 -B tools/review23/report23.py --frozen",
            "python3 -B tools/review23/test23.py -v",
            "```",
            "",
            "- `--frozen`은 보고 시점의 실행 목록을 사용한다. 옵션 없이 실행하면 최신 검산 목록에 맞춰 같은 형식으로 출력한다.",
            "- 현재 결과는 `out/review22/validation.csv`, 각 실행의 `run.json`, `out/review10/<세션>/received/<ID>.json` 또는 `out/review21/<ID>/result.json`에 있다.",
            "- 세 기준선은 `out/review16/baselines/<예제>/cases.csv`와 `verified.json`에 있다. 이전 실행의 공통 결과는 `out/review15/scored/summary.csv`와 `out/review16/legacy/<세션>/summary.csv`에 있다.",
            "- 분석 시점의 원자료 해시와 수치는 `out/review23/receipt.json`, `current.csv`, `excluded.csv`, `budget.json`에 따로 저장한다. 기존 실행 기록은 보존한다.",
            "",
        ]
    )
    return "\n".join(lines)


def analyze(registry=REG / "validation.csv"):
    SOURCES.clear()
    cur, old, plan = current(registry), archived(), proposal()
    doc = notes(cur, old, plan)
    return cur, old, plan, doc


def save(current_rows, old, plan, doc):
    OUT.mkdir(exist_ok=True)
    data = raw(REG / "validation.csv")
    with (OUT / "register.csv").open("xb") as file:
        file.write(data)
    for name, records in [("current", current_rows), ("excluded", old)]:
        with (OUT / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
    with (OUT / "budget.json").open("x") as f:
        json.dump(plan, f, indent=2)
    with DOC.open("x", encoding="utf-8") as f:
        f.write(doc)
    evidence = dict(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=V, text=True
        ).strip(),
        sources=SOURCES,
        counts=[len(current_rows), len(old)],
        report=hashlib.sha256(doc.encode()).hexdigest(),
        analysis={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
    )
    with (OUT / "receipt.json").open("x") as f:
        json.dump(evidence, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frozen", action="store_true")
    mode.add_argument(
        "--snapshot",
        action="store_true",
        help="Create a new comparison supplement once",
    )
    args = parser.parse_args()
    if args.frozen:
        receipt = json.loads(raw(OUT / "receipt.json"))
        cur, old, plan, doc = analyze(OUT / "register.csv")
        SOURCES["out/review22/validation.csv"] = SOURCES.pop(
            "out/review23/register.csv"
        )
        require(receipt["sources"] == SOURCES, "analysis inputs changed")
        require(
            hashlib.sha256(doc.encode()).hexdigest() == receipt["report"],
            "report changed",
        )
    else:
        cur, old, plan, doc = analyze()
    if args.snapshot:
        save(cur, old, plan, doc)
    print(doc, end="")
