"""Render the leader's private HTML template by replacing only the last report-data JSON.
No holdout files, scored or unscored, are discovered here.
"""

import json, sys
from datetime import datetime, timezone, timedelta
from context import V, rd, rows, sha, record, dump, now, commit
from guard34 import D, PIN, RULE

SOURCE = V / "out/review19/after/CAE_report_v2_template.html"
FACTS = V / "out/draft_audit/facts.json"
SAVED = V / "out/review33"
LABEL = b'<script id="report-data" type="application/json">'
KEYS = {"cs": "Crashtral lite-5M", "cm": "Crashtral lite-29M"}
PHYS = "자체 HiDeNN 계열 구현을 사용했습니다. 상용 HiDeNN-AI의 실측 결과는 없습니다."
POWER = "약 51 W 제한 구간과 겹친 실행, 동시 실행, 전력 기록이 불완전한 실행은 정상 전력 단독 학습 시간 비교에서 제외합니다. 장비별로 구분합니다."
TD = "HiDeNN-TD는 E8·E9 각각 180건 중 힘 잔차와 변위 변화의 두 수렴 기준을 충족한 건이 0건이어서 미수렴으로 기록했습니다."


def parts(raw):
    prefix, mark, body = raw.rpartition(LABEL)
    content, sep, suffix = body.partition(b"</script>")
    if not prefix or not mark or not sep:
        raise ValueError("missing report-data")
    return prefix + mark, json.loads(content), sep + suffix


def shell(raw, update):
    head, payload, tail = parts(raw)
    update(payload)
    encoded = (
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=1)
        .replace("<", "\\u003c")
        .encode()
    )
    result = head + b"\n" + encoded + b"\n" + tail
    if parts(result) != (head, payload, tail):
        raise ValueError("changed template structure")
    return result


def closed(root):
    assert sha(root / "results.csv") == rd(root / "finished.json")["sha"]
    return rows(root / "results.csv")


def apply(j, day, selection):
    assert sha(RULE) == PIN
    facts = rd(FACTS)
    impacts = closed(SAVED / "verify/impact")
    phone = closed(SAVED / "verify/phone")
    assert len(impacts) == 4 and all(r["verdict"] == "insufficient" for r in impacts)
    assert len(phone) == 8 and all(
        float(r["delta_mm"]) < 0 and float(r["relative_pct"]) > float(r["matched_mean"])
        for r in phone
    )
    assert len(rows(SAVED / "verified_transition/superseded.csv")) == 11
    for ex in ("E8", "E9"):
        assert len(closed(SAVED / "points" / ex)) == 20
        assert rd(SAVED / "points" / ex / "finished.json")["summary"]["under"] == 20
    j["meta"].update(
        date=day,
        version="v2 · 독립 시험 전 검토본",
        basis="동적 OpenCourant · 정적 CalculiX",
        preview="성능 표는 독립 시험 채점 전까지 비워 둡니다. 학습 설계와 검증 설계의 진단 결과는 따로 설명합니다.",
    )
    j["summary"].update(
        lead=[
            "연구1은 설계 조건 변화, 연구2는 형상과 구조 변화에 대한 예측력을 비교합니다. 각 트랙의 결과를 분리합니다.",
            PHYS,
        ],
        figure=dict(
            img="",
            caption="같은 설계·시점·변위 범위의 해석과 예측을 대조할 예정입니다.",
        ),
    )
    j["summary"]["keys"][-1] = dict(v="7", t="동적 신경망 모델")
    for model in j["models"]:
        name = model["id"]
        if name in KEYS:
            model.update(name=KEYS[name], params="약 5M" if name == "cs" else "약 29M")
        elif not model["params"]:
            model["params"] = "집계 전"
        if name in ("td", "ch"):
            model.update(fam="자체 HiDeNN 계열")
    lr = "E03·E10의 표준화 입력에서 기존 학습률의 0.5배와 2배를 확인하고 있습니다."
    if selection:
        lr = (
            "동적 표준화 모델별 확정값은 "
            + ", ".join(f"{m} {v['rate']:.5g}" for m, v in selection.items())
            + "입니다."
        )
    lr += " MGN-AR은 기존 입력과 학습률 0.000025를 유지합니다."
    j["training"] = [
        ["갱신 예산", "신경망 8,000회, 배치 1, 시드 41"],
        ["학습률", lr],
        [
            "선정 기준",
            "시드 41에서 평균 오차 5% 이상 감소와 예제별 비악화, 시드 42에서 개선 방향 유지가 조건입니다.",
        ],
        ["수렴 기록", "200회마다 검증하며 8,000회 전에 조기 종료하지 않습니다."],
        ["시간 비교", POWER],
    ]
    j["metrics"] = [
        [
            "변형체 변위 상대 L2",
            "강체를 제외한 변위장 전체를 설계별로 비교하고 설계 평균과 성분 통합값을 함께 기록합니다.",
            "%",
        ],
        ["성분 RMSE", "변위 오차 제곱의 성분 평균에 제곱근을 취합니다.", "mm"],
        ["응답", "설계별 지정점과 방향, 최대값 및 발생 시각을 비교합니다.", "mm, ms"],
        [
            "비용",
            "같은 장비와 측정 조건에서 학습 시간·추론 시간·GPU 최대 메모리를 비교합니다.",
            "h, s, GiB",
        ],
    ]
    j["stat"] = (
        "설계 단위 95% 부트스트랩 구간을 사용합니다. 0 예측, 학습 평균, 학습 절점 평균을 같은 마스크로 비교합니다. †는 학습 예산 상한, ‡는 실패, —는 미채점 또는 적용 제외를 뜻합니다."
    )
    j["s1"]["sub"] = "동적 충돌 10개와 정적 구조 2개를 별도로 비교합니다."
    dy, sta, geom = j["s1"]["dyn"], j["s1"]["sta"], j["s2"]
    if "mgn" not in dy["cols"]:
        dy["cols"].insert(0, "mgn")
    dy.update(
        title="동적 충돌 · 변형체 변위 상대 L2 (%)",
        notes=[
            "2 ms 간격의 전체 이력과 1단계 예측을 구분합니다. 독립 시험 순위는 확정 전입니다."
        ],
    )
    sta.update(
        title="정적 구조 · 변위 상대 L2 (%)",
        notes=[
            TD,
            "C-HiDeNN은 기존 검증 40건에서 지정점 처짐을 작게 예측했습니다. 보간 제약의 영향이 확인돼 보정계수 없이 보존했습니다.",
        ],
    )
    geom.update(
        sub="학습 범위 안의 새 치수 조합, 범위 밖 치수, 제외한 구조를 분리해서 평가합니다.",
        notes=[
            "C-HiDeNN은 충돌 학습 설계 4건과 휴대폰 검증 8건에서 정확도가 부족했습니다. 09에는 자기회귀 동적 모델을 적용하지 않습니다."
        ],
    )
    for spec in (dy, sta, geom):
        for row in spec["rows"]:
            row["vals"] = {k: None for k in spec["cols"] if k != "|"}
    # Each holdout stratum gets its own row, preserving the template renderer.
    geom["rows"] = [
        dict(ex=row["ex"] + " · " + label, vals=dict(row["vals"]))
        for row in geom["rows"]
        for label in ("보간", "범위 밖", "구조 제외")
    ]
    for ex in j["s1"]["examples"] + geom["examples"]:
        k = ex["id"]
        f = facts[k]
        counts = f["counts"]
        split = (
            f["split"]
            if isinstance(counts, dict)
            else "학습 %d건, 검증 %d건, 시험 %d건입니다." % tuple(counts)
        )
        ex.update(
            desc=f["desc"].replace(split, "").strip(),
            vars=f["vars"],
            split=split,
            img="",
            cap="독립 시험 후 같은 시점에서 대조합니다.",
            note="",
            qoi=f.get("qoi", ex["qoi"]),
        )
        if k in ("01", "02"):
            cases = sorted(
                [r for r in impacts if r["design"].startswith(k)],
                key=lambda x: x["design"],
            )
            ex["note"] = (
                "학습 설계에서 C-HiDeNN은 정확도 부족으로 종료했습니다. 변위 상대 L2와 0 예측 / 학습 평균 / 절점 평균은 다음과 같습니다. "
                + " ".join(
                    f"{r['design']} {float(r['model']):.2f}% (100 / {float(r['train']):.2f} / {float(r['matched']):.2f}%)."
                    for r in cases
                )
            )
            ex["qoi"] = (
                "변형체 변위와 충돌판 최대 이동·발생 시각입니다. 반력과 에너지는 양쪽 정의가 일치할 때만 비교합니다."
            )
        if k == "09":
            ex.update(
                note="C-HiDeNN 검증 8건의 변위 상대 L2는 41.36% [39.30–43.40]입니다. 기준선은 100 / 76.39 / 12.70%입니다. 패널 처짐을 8건 모두 작게 계산했습니다.",
                qoi="패널의 최대 절대 z 변위 (mm)",
            )
        if k == "E9":
            ex["note"] = (
                "기하 비선형과 변형면 추종 압력을 적용한 CalculiX C3D10 1.6 mm 기준해를 사용합니다. 선형 기준해는 철회했습니다."
            )
    j["cost"].update(
        sub=POWER + " 화면 절전의 인과관계는 확인되지 않았습니다.", rows=[]
    )
    j["changes"] = [
        [
            "학습 조건",
            "가변 배치와 에포크 기준",
            "배치 1과 8,000회 갱신",
            "표본 수와 감독 시점 수를 기록합니다.",
        ],
        [
            "초기 v2 입력",
            "설계 입력 비대칭",
            "모델 간 입력 통일",
            "Crashtral 14건과 PhysicsNeMo 35건을 철회했습니다.",
        ],
        [
            "전역 척도",
            "변환 전 11건",
            "동적 6종 표준화, MGN-AR 원설정",
            "기존 11건을 보존하고 새 ID로 교체했습니다.",
        ],
        [
            "정적 E9",
            "선형",
            "기하 비선형, 변형면 추종 압력",
            "기존 기준해를 철회했습니다.",
        ],
    ]
    if selection:
        revised = [
            f"{m} {v['old']:.5g} → {v['rate']:.5g}"
            for m, v in selection.items()
            if v.get("factor", 1) != 1
        ]
        j["changes"].append(
            [
                "전역 표준화 이후 학습률",
                "표준화 이전 탐색값",
                ", ".join(revised) or "6종 모두 이전 값 유지",
                (
                    "변경 전 GeoTransolver E08 결과를 보존하고 새 ID로 대체합니다."
                    if selection.get("geotransolver", {}).get("factor", 1) != 1
                    else "표준화한 GeoTransolver E08의 설정을 유지합니다."
                ),
            ]
        )
    j["conclusions"] = [
        "독립 시험 전에는 모델의 순위를 확정하지 않습니다.",
        "C-HiDeNN의 충돌·휴대폰 판정은 개발 분할에서의 정확도 부족입니다.",
        TD,
    ]
    j["limits"] = [
        PHYS,
        POWER,
        "초기 v2에서 Crashtral도 전역 설계 변수 두 개만 사용했습니다. 입력 비대칭이 있던 모든 결과는 비교 인용에서 제외합니다.",
        "정적 C-HiDeNN의 보간 제약과 동적 좌굴·용접 회전 전달 차이가 남았습니다.",
        "형상 변경 시험에서 보간과 범위 밖 및 구조 제외 설계의 점수를 혼합하지 않습니다.",
    ]
    j["repro"] = [
        "계산 규약과 고정 해시는 docs/PROTOCOL34.md 및 out/review34에 있습니다.",
        "단편과 과소예측 검산은 docs/REVIEW33.md에 기록했습니다.",
        "학습과 검증 자료로만 채점 경로를 확인했습니다.",
    ]


def render(selection=None):
    day = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d")
    return shell(SOURCE.read_bytes(), lambda j: apply(j, day, selection))


def build(frozen=False):
    out = D / ("report-frozen" if frozen else "report")
    selection = None
    if frozen:
        assert rd(D / "continuation/contract.json")["selection"] == sha(
            D / "complete.json"
        )
        selection = rd(D / "complete.json")["selection"]
    data = render(selection)
    record(
        out,
        dict(
            template=sha(SOURCE),
            facts=sha(FACTS),
            selection=selection,
            split="no-independent-scores",
        ),
    )
    path = out / "CAE_report_v2.html"
    path.write_bytes(data)
    dump(
        out / "verified.json",
        dict(
            at=now(),
            html=sha(path),
            code=commit(),
            template=sha(SOURCE),
            independent_cells=0,
        ),
    )
    print(path, sha(path))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--draft"], ["--after-freeze"])
    build(sys.argv[1] == "--after-freeze")
