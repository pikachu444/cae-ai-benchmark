"""Count only applicable, named networks. No release of N and no imputed MGN-AR/RTX rates."""

from context import *
from budget7 import describe, slots, sensitivity
from statistics import median

ROOT = V / "out/review8"
POLICY = V / "conf/decision_v8.json"
EXCLUDED = [
    ("p1_static", "E8", 7, "정적 열평형 한 장에는 MGN-AR의 시간 이력과 연속 갱신 대상이 없음"),
    ("p1_static", "E9", 7, "정적 NLGEOM 하중 증분은 MGN-AR의 물리적 시간 이력이 아님"),
    (
        "p2_collision",
        "01",
        8,
        "동적 셸에 적용할 확정 신경망은 7종. TD 정적 직교격자와 자체 물리해법은 추가 충돌 신경망에 해당하지 않음",
    ),
    (
        "p2_collision",
        "02",
        8,
        "충돌 셸 시간 이력에 추가 승인된 8번째 신경망 없음. 정적 TD 모드 반복은 제외",
    ),
    ("p2_phone", "09", 7, "정적 솔리드 평형장에 MGN-AR의 연속 물리 시각이 없음"),
    (
        "p2_phone",
        "09",
        8,
        "비정형 C3D10에 직교 축 TD 사상이 없고 물리해법 반복은 신경망 갱신에 해당하지 않음",
    ),
]


def count():
    policy = rd(POLICY)
    info = describe(policy)
    assert (info["base"], info["unbound_main"], info["extra_only_if_spare"], info["pilot_scenario"]) == (
        102,
        0,
        82,
        63,
    )
    assert info["equivalents_scenario"] == 108.3 and info["final_N"] is None
    jobs = slots(policy)
    assert len(set((j["track"], j["example"], j["model"]) for j in jobs if j["stage"] == "main")) == 102
    assert not any("ar" == j["model"][-2:] and j["example"] in ("09", "E8", "E9") for j in jobs)
    return info, jobs


def main():
    info, jobs = count()
    folder = ROOT / "budget" / commit()[:12]
    record(folder, dict(policy=sha(POLICY), calculator=sha(V / "src/budget7.py")))
    table(folder / "scope.csv", jobs)
    table(
        folder / "excluded.csv",
        [dict(track=t, example=e, slot=n, decision="해당 없음", reason=r) for t, e, n, r in EXCLUDED],
    )
    table(folder / "sensitivity.csv", sensitivity(rd(POLICY), jobs))
    dump(folder / "budget.json", info)
    print(info)


if __name__ == "__main__":
    main()
