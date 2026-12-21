"""Generate a reproducible v10 audit section from verified receipts only. No submission or writes to Drive."""

import math, statistics, sys
from context import V, rd, rows, dump, table, sha, commit, record
from roster10 import R, LR, PREV, P, slug
from timing10 import starts, estimate, date

MODELS = {
    "figconvunet": "FIGConvUNet",
    "meshgraphnet": "MeshGraphNet",
    "transolver": "Transolver",
    "geotransolver": "GeoTransolver",
    "meshgraphnet_ar": "MGN-AR",
    "lite-5M": "Crashtral lite-5M",
    "lite-29M": "Crashtral lite-29M",
}
EXAMPLES = ["E03", "E07", "E10"]


def examine():
    proof = rd(LR)
    assert proof["extension_sha"] == sha(LR.parent / "validation.csv") and proof[
        "baseline_sha"
    ] == sha(PREV)
    old = rd(PREV.parent / "verified.json")["selected"]
    val = [
        r for r in rows(PREV) + rows(LR.parent / "validation.csv") if r["role"] == "lr"
    ]
    assert len(val) == 63 + 30 + proof["last"]
    result = []
    for key, model in MODELS.items():
        selection = proof["selected"][key]
        grid = selection["rates"]
        candidates = {}
        for rate in grid:
            batch = [r for r in val if r["model"] == key and float(r["rate"]) == rate]
            assert len(batch) == 3 and {r["ex"] for r in batch} == set(EXAMPLES)
            candidates[rate] = {r["ex"]: float(r["relative_pct"]) for r in batch}
        rate = min(grid, key=lambda lr: (math.prod(candidates[lr].values()), lr))
        assert (
            rate == selection["rate"]
            and (rate in (grid[0], grid[-1])) == selection["edge"]
        )
        result.append(
            dict(
                model=model,
                old=old[key]["rate"],
                rate=rate,
                edge=selection["edge"],
                **candidates[rate],
            )
        )
    return result


def diagnosis(tag):
    f = R / "ar" / tag
    summary = rd(f / "summary.json")
    spec = rd(f / "run.json")["config"]["spec"]
    designs = [rd(x) for x in sorted(f.glob("E*.json"))]
    assert len(designs) == summary["cases"]
    frames = []
    for row in zip(*(d["frames"] for d in designs), strict=True):
        assert len({t["ms"] for t in row}) == 1
        detail = {
            mode + "_" + key: statistics.mean(z[mode][key] for z in row)
            for mode in ("teacher", "rollout")
            for key in ("rel_pct", "rmse_mm")
        }
        frames.append(dict(ms=row[0]["ms"], **detail))
    assert (
        frames[0]["teacher_rmse_mm"] == frames[0]["rollout_rmse_mm"]
        and frames[0]["ms"] == 2
    )
    return dict(spec=spec, summary=summary, frames=frames)


def paired_summary(ex, rate):
    import random

    tag = f"meshgraphnet_ar-{ex}-w1-0"
    run = diagnosis(tag)
    assert run["spec"]["rate"] == rate
    data = R / "ar" / tag
    metadata = rd(data / "run.json")["config"]
    assert metadata["weights"] == sha(LR.parent / "received" / (tag + ".pt"))
    assert metadata["receipt"] == sha(LR.parent / "received" / (tag + ".json"))
    cases = [
        rd(data / (k + ".json"))
        for k in rd(V / "out/review9/prepared" / (ex + ".json"))["val"]
    ]
    model = run["summary"]
    assert model["max_replay_delta_pp"] < 0.01 and model["cases"] == len(cases)
    delta = [c["roll"]["rel_pct"] - c["one"]["rel_pct"] for c in cases]
    gen = random.Random(7842)
    means = sorted(
        statistics.mean(gen.choices(delta, k=len(cases))) for _ in range(5000)
    )
    run.update(
        delta_pp=statistics.mean(delta),
        ci95_pp=[means[124], means[4874]],
        larger=sum(t > 0 for t in delta),
    )
    reference = rd(LR.parent / "received" / (tag + ".json"))
    assert abs(reference["relative_pct"] - model["roll"]["rel_pct"]) < 0.01
    return run


def summary():
    first = R / slug("bend")
    history = starts(first)
    times = {k: history[k] for k in ("queued", "running", "slot0", "slot1")}
    assert all(k in times for k in ("queued", "running", "slot0", "slot1"))
    fmt = lambda stamp: stamp.strftime("%m/%d %H:%M:%S")
    roster = rd(R / "roster.json")
    assert roster["lr_sha"] == sha(LR)
    plan = rd(first / "run.json")["config"]["plan"]
    assert plan["slots"] == roster["waves"]["bend"]["slots"]
    quota = rd(first / "before.json")
    sims = [estimate(roster, quota, times["queued"], rate=x) for x in (1.0, 1.2)]
    models = examine()
    selected_ar = roster["rates"]["meshgraphnet_ar"]
    diagnostics = {ex: paired_summary(ex, selected_ar) for ex in EXAMPLES}
    d = diagnosis("baseline")
    b = d["summary"]
    left = rd(LR.parent / "before.json")
    right = rd(LR.parent / "after.json")
    mask = rd(R / "ar_masks/795ab8904f/summary.json")
    activity = rd(R / "ar_start/bf922ddf75/summary.json")
    assert mask["sha"] == sha(R / "ar_masks/795ab8904f/checks.csv")
    delta = (right["used_s"] - left["used_s"]) / 3600.0
    pilots = rows(LR.parent / "validation.csv")
    device = [
        sum(
            float(r["seconds"]) + float(r["validation_s"])
            for r in pilots
            if phase in r["id"]
        )
        / 3600
        for phase in ("-w1-", "-w2-")
    ]
    interp = {}
    for label, folder in [
        ("E8", R / "thermal"),
        ("E9", R / "housing"),
        ("09", V.parents[1] / "Phase02/geometry_v2/out/neural10/phone"),
    ]:
        a = [
            float(r["interp_pct"])
            for r in rows(folder / "lift.csv")
            if r["split"] == "val"
        ]
        assert len(a) == (8 if label == "09" else 20)
        interp[label] = dict(
            count=len(a),
            mean=statistics.mean(a),
            max=max(a),
            sha=sha(folder / "lift.csv"),
        )
    items = [
        "## 10차 확장 탐색과 본실행 개시",
        "",
        "아래 9차는 확장 전 기록이다. 신경망 본실행은 시드 41, 배치 1, 8,000회 갱신으로 고정했다. 200회마다 검증하고 최근 8번의 개선 정체를 기록한다. 조기 종료 없이 최종 체크포인트를 보존한다.",
        "",
        f"검증 설계만 사용했다. 기존 63건과 1차 확장 30건, 추가 한 단계 {rd(LR)['last']}건을 합쳤다. 모든 후보는 800회다. 세 예제 각각의 최저 상대 L2 대비 비율을 구한 뒤 기하평균이 가장 작은 LR을 골랐다. FIG 원 격자 대조는 제외했다. 표의 수치는 확정 LR에서의 검증 상대 L2(%)다.",
        "",
        "|모델|직전 LR|확정 LR|E03|E07|E10|탐색 경계|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in models:
        items.append(
            f"|{r['model']}|{r['old']:.4g}|{r['rate']:.4g}|{r['E03']:.3f}|{r['E07']:.3f}|{r['E10']:.3f}|"
            + ("경계, 바깥쪽 미확인" if r["edge"] else "내부")
            + "|"
        )
    items.extend(
        [
            "",
            f"- 후보별 갱신·저장 및 검증 시간의 합은 1차 30건 {device[0]:.3f} GPU시간, 마지막 12건 {device[1]:.3f} GPU시간이다. 준비·유휴를 포함한 쿼터와 구분한다.",
            f"- 확장 과정의 Kaggle 쿼터 차감 {delta:.3f}시간, T4 두 장 할당 기준 {2 * delta:.3f} GPU시간 상당. 준비 및 검증 포함.",
            f"- 본실행은 KST {fmt(times['queued'])} 대기열 진입, {fmt(times['running'])} 실행 상태 확인. 최초 양수 갱신 보고는 GPU 0 {fmt(times['slot0'])}, GPU 1 {fmt(times['slot1'])}다. 실제 첫 연산보다 늦게 관측될 수 있다.",
            f"- 연구1 동적 70건과 정적 12건, 연구2 충돌 14건과 휴대폰 6건이다. 합계 102건, 816,000회다. 시점 수는 직접 예측은 관측된 미래 시점 모두, 시각 조건·자기회귀·정적은 표본당 1개로 집계한다.",
            f"- 9차 실측, 검증 40회, 미측정 예제 비용 대입, 세션당 준비 10분으로 {sims[0]['busy_device_h']:.1f} GPU시간, T4 두 장 병렬 {sims[0]['session_h']:.1f} 세션시간을 추정했다. 주간 갱신 {date(quota['reset']):%m/%d %H:%M} 반영 시 최초 예상 종료 {date(sims[0]['estimated_end']):%m/%d %H:%M} KST, 연산 20% 지연 시 {date(sims[1]['estimated_end']):%m/%d %H:%M} KST. FE가 필요할 때 준비되고 실패가 없는 조건이며 독립 시험은 제외했다.",
            "",
            "### MGN-AR 초기 충돌과 전개 오차",
            "",
            f"9차 E10의 보존 체크포인트(LR {d['spec']['rate']:.3g}, 800회)로 검증 {b['cases']}건을 CPU에서 재생했다. 이전 두 위치를 FE 정답으로 매번 다시 주는 2 ms 한 단계 오차는 {b['one']['rel_pct']:.3f}% / {b['one']['rmse_mm']:.3f} mm, 예측을 계속 되먹이는 전개 오차는 {b['roll']['rel_pct']:.3f}% / {b['roll']['rmse_mm']:.3f} mm다. 전개 상대 L2의 기존 회수값과 최대 차는 {b['max_replay_delta_pp']:.6g}%p다. 새 LR의 본학습 성능은 별도로 평가한다.",
            "",
            "|시점|한 단계 RMSE (mm)|전개 RMSE (mm)|한 단계 상대 L2 (%)|전개 상대 L2 (%)|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in d["frames"]:
        items.append(
            f"|{row['ms']} ms|{row['teacher_rmse_mm']:.4f}|{row['rollout_rmse_mm']:.4f}|{row['teacher_rel_pct']:.3f}|{row['rollout_rel_pct']:.3f}|"
        )
    items.extend(
        [
            "",
            f"- 초기 위치와 이전 속도를 같은 값으로 주는 첫 전이부터 큰 오차가 관찰된다. 이후에는 정답 상태를 다시 주는 경우와 전개가 벌어진다. 2 ms 첫 충격 예측과 누적을 함께 고려한다. E10 정답 궤적에서 가속도 항을 0으로 놓은 한 단계 공식의 오차도 {activity['E10']['zero_accel_pct']:.3f}%다. 낮은 한 단계 변위 오차만으로 충격 가속도를 잘 배웠다고 해석할 수 없다.",
            f"- E03·E07·E10 학습·검증 {mask['cases']}건의 FE 구속·마스크와 초기 속도를 대조했다. {mask['steps']}개 전이에 정답 2차 차분을 넣으면 최대 변형체 복원 오차는 {mask['max_body_mm']:.6g} mm다. 이 검사 범위 밖의 구현 결함 가능성은 남는다.",
            "",
            "### 데이터 차이에 따른 각색",
            "",
            "|항목|공식 동적 레시피 또는 프로젝트 기본|이번 적용|이유|",
            "|---|---|---|---|",
            "|연구1 E02|고정 길이 미래 위치|등록된 wall_ke_stop 38건은 실제 0.5 ms 저장 시점까지, AR은 완전한 2 ms 간격만 적용|저장 중단 후 응답 부재. 종료까지의 전체 이력으로 해석하지 않는다|",
            "|연구2 01·02|Crashtral 5항|H3D 변위·강체 제거 잔차·요소 내 상대 변위 3항만 적용|VM·소성변형률 시계열이 없다. 최대값 이력은 대체하지 않는다|",
            "|정적 E8·E9·09|충돌 셸 및 강체, 시계열|C3D10 꼭짓점과 재료·설계 값을 사용하고 공통으로 중간 절점 변위를 양 끝 평균으로 복원해 전체 절점 변위를 감독·평가한다. Crashtral은 변위·잔차·상대 변위만 적용|정적 고체로 각색. 자원 제약으로 중간 절점에서 독립적인 2차 변형을 출력하지 못한다. 영향은 lift.csv로 공개한다|",
            "|정적 PhysicsNeMo|좌표와 두께 또는 질의 시각, 미래 위치 MSE|좌표와 절점 재료 비율, 학습 분할로 표준화한 설계·하중. 변위 표준화 MSE. Transolver·GeoTransolver는 활성화 체크포인트 사용|정적 단일 시점과 열·압력 조건을 구분하며 GPU 메모리를 절감한다|",
            "",
            "정답 꼭짓점에서 중간 절점을 복원한 경우의 검증 설계별 상대 L2 평균과 최댓값은 다음과 같다. 학습된 모델의 오차와 구분한다.",
            "",
            *[
                f"- {label} 검증 {vals['count']}건 평균 {vals['mean']:.4f}%, 최대 {vals['max']:.4f}%."
                for label, vals in interp.items()
            ],
            "",
            "### 재검증 근거",
            "",
            f"- 확장 코드 {rd(LR.parent / 'run.json')['code']}, 본실행 첫 세션 {rd(first / 'run.json')['code']}.",
            f"- 정책 conf/decision_v10.json SHA-256 {sha(P)}.",
            f"- out/review10/cae-p1-expand-v10/verified.json SHA-256 {sha(LR)}.",
            f"- out/review10/roster.json SHA-256 {sha(R / 'roster.json')}.",
            "- out/review10/ar/baseline/summary.json, ar_masks/795ab8904f/checks.csv, ar_start/bf922ddf75/checks.csv.",
            "- Oracle에서 src/dispatch10.py verify와 src/evidence10.py --check-only로 확인한다.",
            "",
            "---",
            "",
        ]
    )
    rows_ar = [
        "### 확정 학습률에서의 2 ms 자기회귀 진단",
        "",
        f"시드 41, LR {selected_ar:.3g}, 800회 검증 체크포인트다. 각 설계의 궤적 상대 L2와 성분 RMSE를 각각 구하고 설계마다 같은 비중을 줬다. 차이는 전개에서 한 단계를 뺀 값이다. 설계별로 짝을 유지한 부트스트랩 5,000회(시드 7842)로 차이의 95% 구간을 계산했다. 학습 시드나 LR 선택의 불확실성은 포함하지 않는다.",
        "",
        "|예제|검증 건수|한 단계 % / mm|전개 % / mm|차이 %p [95% CI]|첫 2 ms 오차 %|전개 오차가 더 큰 건수|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ex, run in diagnostics.items():
        m = run["summary"]
        lo, hi = run["ci95_pp"]
        rows_ar.append(
            f"|{ex}|{m['cases']}|{m['one']['rel_pct']:.3f} / {m['one']['rmse_mm']:.3f}|{m['roll']['rel_pct']:.3f} / {m['roll']['rmse_mm']:.3f}|{run['delta_pp']:.3f} [{lo:.3f}, {hi:.3f}]|{run['frames'][0]['teacher_rel_pct']:.3f}|{run['larger']}|"
        )
    rows_ar.extend(
        [
            "",
            "검증 근거는 out/review10/ar/meshgraphnet_ar-E*-w1-0/ 및 out/review10/audit/*_selected.csv다. 아래 E10의 9차 결과는 다른 LR에서 재생한 진단이다.",
            "",
        ]
    )
    at = items.index("### MGN-AR 초기 충돌과 전개 오차")
    items[at:at] = rows_ar
    return "\n".join(items) + "\n", dict(
        diagnostics=diagnostics,
        selection=models,
        ar=d,
        forecast=sims,
        status={k: v.isoformat() for k, v in times.items()},
        quota_h=delta,
        device_h=device,
        interpolation=interp,
    )


if __name__ == "__main__":
    body, result = summary()
    folder = R / "audit"
    if sys.argv[1:] == ["--write"]:
        record(folder, dict(policy=sha(P), roster=sha(R / "roster.json"), lr=sha(LR)))
        table(folder / "rates.csv", result["selection"])
        table(folder / "E10_2ms.csv", result["ar"]["frames"])
        for ex, diag in result["diagnostics"].items():
            table(folder / (ex + "_selected.csv"), diag["frames"])
        dump(folder / "report.json", result)
        (folder / "evidence.md").write_text(body)
    else:
        assert sys.argv[1:] == ["--check-only"]
    assert (
        rd(folder / "report.json") == result
        and (folder / "evidence.md").read_text() == body
    )
    print(
        "verified",
        len(result["selection"]),
        len(result["ar"]["frames"]),
        result["status"],
    )
