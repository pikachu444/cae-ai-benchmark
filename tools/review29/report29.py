"""Review only signed, completed pairs. Publish aggregates, never prediction fields."""

import sys, time
from statistics import median
from context import V, rd, sha, now, dump, commit, rows
from decision27 import decide
from global29 import D, P, verified
from telemetry25 import stream
from report25 import stamp
from assign28 import F, K
from lane25 import LEDGER, OUT


def radius(source):
    actual = []
    for v in source:
        w = P / "gpu" / v["id"]
        rec = rd(w / "receipt.json")
        assert all(str(rec[k]) == x for k, x in v.items())
        assert rec["proof"] == sha(w / "verified.json") and rec["config"] == sha(
            w / "run.json"
        )
        proof = rd(w / "verified.json")
        assert proof["result"] == sha(w / "result.json")
        assert (
            rec["case_pct"] == proof["scored"]["case_pct"]
            and rec["case_mm"] == proof["scored"]["case_mm"]
        )
        for name in ("zero", "train_mean", "matched_mean"):
            assert abs(rec[name] - proof["scored"][name]) < 1e-7
        actual.append(rec)
    return decide(actual), actual


def aggregate(n):
    source = rows(P / "validation.csv")[:n]
    assert len(source) == n and n in (6, 12)
    results, items = radius(source)
    proof = rd(P / ("decision-%s.json" % (41 if n == 6 else 42)))
    assert all(results[k] == proof[k] for k in results)
    joint = verified() if n == 12 else None
    t = "\n".join(
        [
            "# GeoTransolver 검증 대조",
            "",
            "동적 E03·E10, 노트북 RTX 3060, FP32, 배치 1, LR 5e-5, 800회. 같은 예제·시드 안에서 가중치 초기값과 학습 순서의 해시, 검증 설계, 평가 시점, 변형체 마스크를 대조했다. 변위는 mm 단위로 역변환한 뒤 공통 채점했다. E03 시드 41은 탐색적이다. E03 절점 평균은 같은 연결 설계쌍이 두 개뿐이므로 참고용이다. 독립 시험 순위에 포함하지 않는다.",
            "",
            "| 예제 | 시드 | 조건 | 상대 L2 % | 원설정 대비 개선 % | RMSE mm | 0 % | 학습 평균 % | 절점 평균 % | 훈련 초/회 | 벽시계 분 |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in items:
        base = next(
            v
            for v in items
            if v["ex"] == r["ex"] and v["seed"] == r["seed"] and v["arm"] == "control"
        )
        improve = 100 * (1 - r["case_pct"] / base["case_pct"])
        t += f"\n| {r['ex']} | {r['seed']} | {r['arm']} | {r['case_pct']:.3f} | {improve:+.2f} | {r['case_mm']:.3f} | {r['zero']:.3f} | {r['train_mean']:.3f} | {r['matched_mean']:.3f} | {r['seconds'] / 800:.4f} | {r['wall_s'] / 60:.2f} |"
    d = results["delta_pct"]
    what = {
        "repeat": "시드 42의 세 조건을 모두 반복한다",
        "retain": "원설정 반경을 유지한다",
        "adopt": "학습 이웃 거리 반경을 채택한다",
    }[results["decision"]]
    t += f"\n\n반경 개선율은 E03 {d['E03']:+.2f}%, E10 {d['E10']:+.2f}%다. 사전에 정한 기준에 따라 {what}."
    if joint:
        t += " 전역 입력은 " + (
            "네 쌍이 모두 통과해 표준화를 채택한다. 다른 여섯 모델을 각각 대조한다."
            if joint["decision"] == "adopt"
            else "네 쌍 모두 5% 이상이라는 조건을 만족하지 못해 현행을 유지한다."
        )
    else:
        t += " 전역 입력 표준화의 판정은 두 번째 시드까지 기다린다."
    t += "\n\n## 장비 상태\n\n동일 모델의 비교에서 GPU 클록과 전력 제한의 영향을 분리할 수 없어 시간을 알고리즘 효율 순위로 해석하지 않는다. 아래는 각 실행의 벽시계 구간에 포함된 보드 표본이다.\n\n| 예제 | 시드 | 조건 | 표본 | GPU 중앙 % | SM 중앙 MHz | 전력 중앙 W | 최대 할당 GB | 최저 여유 GB |\n|---|---:|---|---:|---:|---:|---:|---:|---:|"
    frames = list(stream(OUT / "device.jsonl"))
    for r in items:
        w = P / "gpu" / r["id"]
        start = rd(w / "run.json")["started"]
        end = rd(w / "result.json")["ended"]
        state = rd(w / "state.json")
        seen = [f for f in frames if start <= float(f["t"]) <= end]
        cells = []
        for key in ["utilization.gpu", "clocks.sm", "power.draw"]:
            values = [
                float(f[key]) for f in seen if str(f[key]).replace(".", "").isdigit()
            ]
            cells.append(f"{median(values):.1f}" if values else "미측정")
        t += (
            f"\n| {r['ex']} | {r['seed']} | {r['arm']} | {len(seen)} | "
            + " | ".join(cells)
            + f" | {state['peak_allocated'] / 1e9:.3f} | {state['min_available'] / 1e9:.3f} |"
        )
    t += "\n\n근거는 `out/review27/validation.csv`, `out/review27/gpu/<id>/{initial,receipt,verified}.json`, `out/review25/device.jsonl`, `out/review29/registered.json`이다. 반경 사전등록은 `6661759`, 별도 전역 입력 규칙은 `ef08ec4`다.\n"
    if joint and joint["decision"] == "adopt":
        from datetime import datetime
        from eta29 import render

        cost = rd(D / "pc-forecast.json")
        launch = rd(D / "global.json")
        assert cost["at"] < launch["at"]
        assert launch["decision"] == joint["decision"]
        t += render(cost["estimate"], datetime.fromisoformat(launch["at"]).timestamp())
        from lineage29 import check, SUMMARY

        evidence = rd(SUMMARY)["evidence"]
        score = check()
        t += f"""
## 배정 전환과 기존 결과 인용 범위

- 12건 검증 뒤 이전 실행기의 다음 MGN-AR 8,000회 예약을 철회했다. 이전 실행기는 `after_geo27` 상태 검사에서 AssertionError로 종료됐다. 12건의 검증 영수증, 후속 배정 기록과 새 실행 시작 기록을 `tools/review29/lineage29.py --check`로 대조했다.
- 첫 후속 대조는 {stamp(evidence["started"])} KST 시작한 `{evidence["first"]}`이다. MGN-AR, Transolver, MGN, lite-5M, lite-29M, FIGConvUNet 순서로 각각 두 예제 × 두 시드 × 두 조건을 확인한다. 48건 검산 뒤 채택 모델만 동적 설계 입력을 표준화한다.
- 전환 직전 8,000회 회수 11건 가운데 GeoTransolver E08은 구설정으로 분류했다. 나머지 10건은 모델별 판정 전까지 비교 인용을 보류한다. 이전 11건 모두 수렴 평탄부가 확인되지 않았다.
- GeoTransolver E08의 검증 상대 L2 {score["case_pct"]:.3f}%는 구설정 이력이다. 기준선은 0 예측 {score["zero"]:.3f}%, 학습 평균 {score["train_mean"]:.3f}%, 절점 평균 {score["matched_mean"]:.3f}%다. 기존 필드와 체크포인트를 보존했다. 교체용 ID는 `{evidence["successor"]}`다.
- 정적 휴대폰 09는 학습 설계 통계로 이미 표준화됐으므로 동적 변경에서 제외한다. 근거와 조건부 회수 절차는 STATIC29.md에 기록했다.
"""
        from progress29 import verified_rows, lines

        pair = verified_rows(D)[:2]
        if len(pair) == 2:
            a, b = pair
            assert [a["arm"], b["arm"]] == ["control", "global_z"]
            assert all(
                (r["ex"], r["model"], r["seed"]) == ("E03", "meshgraphnet_ar", 41)
                for r in pair
            )
            table = lines(pair)
            assert len(table) == 3
            t += "\n## 후속 대조 첫 쌍의 동일성 점검\n\n" + "\n".join(table)
            t += f"""

E03 MGN-AR 시드 41의 RMSE는 원설정 {a["case_mm"]:.3f} mm, 표준화 {b["case_mm"]:.3f} mm다. 두 실행 모두 같은 초기 가중치와 순서로 800회를 마쳤다. 이 쌍은 표준화 판정 기준에 미달했다. 두 예제·두 시드의 전체 대조는 계속하며 다른 모델에 이 결과를 적용하지 않는다. 후속 대조의 진행표는 STATUS.md와 `out/review29/validation.csv`에 남긴다.
"""
    return t


def status(n):
    jobs = [x for x in rd(LEDGER)["jobs"].values() if x["spec"]["role"] == "main"]
    done = sum(x["stage"] in ("verified", "investigate") for x in jobs)
    a, b = rd(K / "progress.json"), rd(F / "progress.json")
    phone = rd(V.parents[1] / "Phase02/geometry_v2/out/blind28/phone/progress.json")
    text = f"### 29차 검증 진행 · {stamp(time.time())} KST\n\n이 절이 앞선 28차 이하 과거 배정과 예상 시각을 대체한다. 8,000회 본실행 검증 {done}/102건, 대조 {n}/12건. 휴대폰 별도 기준해 {phone['n']}/20건 봉인, 채점 0건. Kaggle 1 {a['state']} (STOP 유지), 2 {b['state']} (09 세 건). 총 잔여표는 docs/REVIEW28.md를 참조한다.\n\n"
    return text + aggregate(n).replace(
        "# GeoTransolver", "#### GeoTransolver", 1
    ).replace("## 장비 상태", "#### 장비 상태")


if __name__ == "__main__":
    n = int(sys.argv[1])
    content = aggregate(n)
    path = V / "docs/REVIEW29.md"
    if sys.argv[2:] == ["--check"]:
        assert content == path.read_text()
    else:
        assert sys.argv[2:] == ["--render"]
        path.write_text(content)
        temp = D / "status.tmp"
        temp.write_text(status(n))
        temp.replace(V / "out/status00-!0000000000029.md")
        dump(
            D / f"report{n}.json",
            dict(
                at=now(), code=commit(), proof=sha(path), count=n, source=sha(__file__)
            ),
        )
