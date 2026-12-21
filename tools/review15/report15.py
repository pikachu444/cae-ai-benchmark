"""Build an auditable Korean STATUS fragment from local, held validation evidence."""

import ast, base64, io, lzma, hashlib, zipfile
from context import V, sha, rd, rows, now, commit, dump

OUT = V / "out/review15"
R = V / "out/review10"
DATA = V / "out/review9/prepared"
EX = ("E03", "E07", "E10")
KEYS = {
    "lite-5M": "lite-5M",
    "lite-29M": "lite-29M",
    "meshgraphnet": "MGN",
    "meshgraphnet_ar": "MGN-AR",
    "transolver": "Transolver",
    "geotransolver": "GeoTransolver",
    "figconvunet": "FIGConvUNet",
}


def bundled(wave):
    root = R / f"cae-main-{wave}-v10"
    record = rd(root / "run.json")
    cfg = record["config"]
    content = (root / "private/probe.py").read_bytes().split(b"\n", 1)[1]
    assert hashlib.sha256(content).hexdigest() == cfg["script_body_sha256"]
    (encoded,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(content).body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "ARCHIVE" for t in node.targets)
    ]
    raw = lzma.decompress(base64.b64decode(encoded))
    assert hashlib.sha256(raw).hexdigest() == cfg["plan"]["zip_sha256"]
    assert sha(DATA / "ready.json") == cfg["plan"]["data"]["manifest"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files = {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    for n in [
        "src/dynamic10.py",
        "src/runner10.py",
        "src/armadillo/fields.py",
        "src/armadillo/model.py",
        "src/nemo8/reference.py",
        "src/nemo8/models.py",
        "src/ar9.py",
        "src/armadillo/adapter.py",
        "conf/armadillo.json",
    ]:
        assert files[n] == sha(V / n)
    return files, record["code"], cfg["plan"]["data"]["sha256"]


def publish(folder):
    cert = rd(folder / "receipt.json")
    for name, h in cert["digests"].items():
        assert sha(folder / name) == h
    left, first, d1 = bundled("bend")
    right, second, d2 = bundled("front")
    assert left == right and d1 == d2
    summary = rows(folder / "summary.csv")
    by = {(r["ex"], r["model"]): r for r in summary}
    original = rows(folder / "original.csv")
    assert len(original) == 21
    unfinished = [
        r["ex"] + " " + KEYS[r["model"]]
        for r in original
        if r["convergence"] == "미수렴"
    ]
    assert len(unfinished) == 11
    data = []
    for ex in EX:
        settings = rd(OUT / (ex + "_inputs.json"))
        evidence = OUT / (ex + "_inputs.csv")
        assert sha(evidence) == settings["details"]
        data.extend(rows(evidence))
    assert len(data) == 34
    for ex in EX:
        features = rd(OUT / (ex + "_features.json"))
        assert features["details"] == sha(OUT / (ex + "_features.csv"))
        for model in ("MGN", "Transolver_FIG", "GeoTransolver"):
            group = features["features"][model]
            assert group["val_with_identical_train"] == 0 and group["max_identical"] == 1
    done = cert["certified"]
    entries = rows(folder / "cases.csv")
    for ex, low, high in zip(EX, (1, 96, 56), (5, 96, 56)):
        counts = [int(r["training_count"]) for r in entries
                  if r["model"] == "matched_mean" and r["ex"] == ex]
        assert (min(counts), max(counts)) == (low, high)
    assert cert["complete"] == (folder.name == "scored")
    if cert["complete"]:
        assert done == 21 and len(entries) == 340
    fixed = OUT / "nominal_clock.csv"
    assert sha(fixed) == rd(OUT / "nominal_clock.json")["details"]
    clock = rows(fixed)
    observed = {(r["id"], r["model"]): float(r["relative_pct"]) for r in entries
                if r["model"].startswith("lite-")}
    assert len(observed) == len(clock) == 68
    for row in clock:
        assert observed.pop((row["id"], row["model"])) == float(row["observed_pct"])
    jitter = max(abs(float(r["difference_pp"])) for r in clock)
    peak = max(
        (r for r in entries if r.get("delta_pp")), key=lambda r: float(r["delta_pp"])
    )
    lines = [
        "### 15차 평가 동일성 검산 · 기존 21건의 계열별 순위 인용 금지",
        f"- 검증셋 전용 기록입니다. 원래 21건의 케이스별 지표 검산 완료. 고정 가중치로 정답 입력을 비우고 변위장을 저장해 공통 재채점한 실행은 {done}/21건입니다. 독립 시험 전입니다.",
        "- (a) 세 예제 모두 일곱 모델의 검증 ID와 순서가 같습니다. 학습·검증 건수는 E03 113·15, E07 96·12, E10 56·7입니다. 훈련과 검증 ID 교집합은 비었습니다.",
        f"- (b) 원본은 MGN-AR만 2 ms이고 나머지는 0.5 ms입니다. 공통 격자는 초기 프레임을 빼고 2 ms 간격으로 E03 5개, E07 7개, E10 18개를 사용합니다. 같은 FE 프레임을 선택했고 보간하지 않았습니다. 기록 시각의 최대 편차는 {max(float(r['max_jitter_ms']) for r in data):.6f} ms입니다.",
        "- (c) 강체를 제외한 요소 연결 절점과 부품 번호에서 따로 계산한 마스크가 34건 모두 같습니다. E03은 충돌체와 지지대 2·3·4를 제외합니다. E07·E10은 2번을 제외합니다.",
        f"- (d) 제출 커밋 {first[:7]}·{second[:7]}의 코드 묶음 {len(left)}개 파일과 데이터 묶음이 같습니다. dynamic10.Dynamic.validation에서 설계별 변위 상대 L2와 성분 RMSE를 계산하고 runner10.train에서 설계별 같은 가중치로 평균했습니다. 공통 스크립트가 원래 분모와 성분 수를 대조했습니다.",
        "- (e) Crashtral의 검증 정답 누출 증거는 없습니다. 정답을 빈 사전으로 바꿔 추론했습니다. 초기 형상에서 패치와 접촉 거리를 재생성했습니다. 시간별 평균·스케일은 학습 정답으로 계산하며, 학습 265건으로 다시 계산한 네 통계가 저장값과 정확히 같습니다. 스케일은 회전 복원에도 쓰입니다.",
        f"- 실제 해석 시각까지 제외하고 초기 입력과 미리 정한 2 ms 질의 시각만 사용한 Crashtral 대조 68건에서 설계별 상대 L2 변화는 최대 {jitter:.6f}%p입니다.",
        f"- (f) 변위는 mm입니다. Crashtral은 시점별 변위 역변환, 직접 예측 4종은 위치 역변환 후 초기 좌표 차감, MGN-AR은 초기 좌표 대비 변화에 길이 배율을 곱합니다. 변위·위치 왕복 최대 오차는 {max(float(r[k]) for r in data for k in ('roundtrip_crashtral_mm', 'roundtrip_position_mm')):.7f} mm입니다.",
        "- (g) 0 예측의 상대 L2는 세 예제 모두 100%입니다. 평균 기준선은 예제별 학습 변형체 절점들의 시점별 평균 변위 벡터를 모든 절점에 적용했습니다. 절점별 평균은 부품 번호와 변형체의 요소 연결 순서까지 같은 학습 설계에 한정합니다. 설계당 E03 1~5건, E07 96건, E10 56건으로 계산해 E03의 표본이 작습니다.",
        "- 입력 차이 때문에 아래 표는 구현 검산에만 사용합니다. Crashtral은 초기 속도·간격, MGN-AR은 초기 속도를 받습니다. 직접 예측 4종에는 속도가 명시되지 않고 동적 GeoTransolver에는 두께도 명시되지 않습니다. 검증 34건에서 이들 4종의 입력 텐서가 학습 설계와 완전히 일치하는 사례는 없습니다. 입력 차이가 성능 격차에 얼마나 기여했는지는 분리되지 않았습니다.",
        "- 원 T4 예측장은 저장되지 않았습니다. 아래는 Oracle CPU 재생값입니다. 원래 프레임에서 T4와 CPU의 설계별 상대 L2 최대 편차는 "
        + peak["id"]
        + " "
        + KEYS[peak["model"]]
        + f" {float(peak['delta_pp']):.6f}%p입니다. 이 차이를 반영해 원래 수치와 구분합니다.",
        "- 8,000회 고정 종료 후 미수렴 11건은 "
        + ", ".join(unfinished)
        + "입니다. 나머지 10건은 평탄화 관측입니다.",
        "",
        "공통 2 ms 검증값 · 셀은 설계 평균 상대 L2(%) / RMSE(mm)입니다.",
        "",
        "| 구현 또는 기준선 | E03 | E07 | E10 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [("zero", "0 예측"), ("train_mean", "학습 평균 벡터"), ("matched_mean", "동일 연결 절점별 평균"), *KEYS.items()]:
        cells = []
        for ex in EX:
            r = by.get((ex, key))
            cells.append(
                f"{float(r['case_pct']):.3f} / {float(r['case_mm']):.4f}"
                if r and r.get("certified") != "False"
                else "대기"
            )
        lines.append("| " + " | ".join([label] + cells) + " |")
    if done < 21:
        lines += ["", "대기로 표시된 칸은 설계별 검산이 진행 중입니다."]
    else:
        changes = [abs(float(r["case_pct"]) - float(r["replay_pct"])) for r in summary
                   if r.get("replay_pct") and r["model"] != "meshgraphnet_ar"]
        assert len(changes) == 18
        lines += [
            "",
            f"자기회귀 외 18건의 동일 CPU 예측장에서 0.5 ms 전체와 2 ms 부분집합의 설계 평균 상대 L2 차이는 최대 {max(changes):.4f}%p입니다.",
            "기존 장비의 설계별 수치와 CPU 재생의 차이, 그리고 시간 격자 변경 효과는 summary.csv에 구분했습니다.",
        ]
    lines += [
        "",
        f"근거는 Phase01/v2/out/review15/{folder.name}/summary.csv, cases.csv, original.csv와 *_inputs.json입니다. 총합 기준 지표와 프레임·마스크 해시도 함께 저장했습니다. 갱신 {cert['checked']}.",
    ]
    lines.extend([
        "시각 대조 근거는 out/review15/nominal_clock.csv입니다. 원본과 일치하는 T4 예측장 비교는 원본 부재로 불가능합니다.",
        "후속 비교에서는 같은 초기 조건과 시간 격자를 사용하고 검증 시 예측장을 함께 보관해야 합니다. 이번 검산에서 본학습 코드는 변경하지 않았습니다.",
    ])
    target = V / "out/status00-!0015.md"
    tmp = target.with_suffix(".partial")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(target)
    dump(
        folder / "status_receipt.json",
        dict(
            sha=sha(target),
            reporter=sha(__file__),
            commit=commit(),
            at=now(),
            scores=sha(folder / "receipt.json"),
            nominal=sha(fixed),
            source=left,
            first=first,
            second=second,
            data=d1,
        ),
    )
    print(done, sha(target))


if __name__ == "__main__":
    import sys

    assert __debug__ and sys.argv[1:] in (["partial"], ["scored"])
    publish(OUT / sys.argv[1])
