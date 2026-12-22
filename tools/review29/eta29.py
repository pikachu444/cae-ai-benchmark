"""Conditional notebook scheduling estimates. Keep T4 costs in the preregistration separate."""

from statistics import median
from lane25 import OUT
from global29 import D, P
from context import sha, rd, rows, dump, commit, now
from prep29 import MODELS
from report25 import stamp


def forecast(samples, ref, prior):
    # Only already available control arms. Two possible clock regimes, not an inferential interval.
    assert set(ref) == set(MODELS) | {"geotransolver"}
    assert len(prior) == 11 and all(int(x["updates"]) == 8000 for x in prior)
    controls = {
        (r["ex"], int(r["seed"])): float(r["wall_s"])
        for r in samples
        if r["arm"] == "control"
    }
    assert set(controls) == {(e, s) for e in ("E03", "E10") for s in (41, 42)}
    assert all(r["machine"] == "RTX3060" for r in samples)
    gaps = []
    for left, right in zip(samples, samples[1:]):
        a = rd(P / "gpu" / left["id"] / "result.json")["ended"]
        b = rd(P / "gpu" / right["id"] / "run.json")["started"]
        assert a <= b
        gaps.append(b - a)
    delay = median(gaps)
    totals = {}
    for seed in [41, 42]:
        one = sum(controls[e, seed] for e in ("E03", "E10"))
        # Two seeds times two settings for each example.
        cost = {
            m: (4 * one * ref[m] / ref["geotransolver"] + 8 * delay) / 3600
            for m in MODELS
        }
        totals[str(seed)] = dict(hours=cost, total=sum(cost.values()))
    # A few prior runs were on Kaggle. Use only the PC model estimates to price possible PC reruns.
    rerun = sum(ref[row["model"]] * 8000 for row in prior) / 3600
    return dict(
        overhead_s=delay,
        conditions=totals,
        rerun_geo_h=ref["geotransolver"] * 8000 / 3600,
        rerun_upper_h=rerun,
    )


def pre():
    base = rd(OUT / "summary.json")
    first = rows(P / "validation.csv")[:10]
    assert len(first) == 10
    prior = rows(OUT / "validation.csv")
    assert sha(OUT / "validation.csv") == base["validation"]
    return forecast(first, base["forecast"]["per_update"], prior)


def render(timing, start):
    hours = timing["conditions"]
    a, b = sorted(v["total"] for v in hours.values())
    early = stamp(start + a * 3600)
    late = stamp(start + b * 3600)
    geo = timing["rerun_geo_h"]
    limit = timing["rerun_upper_h"]
    return f"""
## 추가 48건의 자원 전망

사전 계산한 T4 기준은 대조 2.63 GPU-h, 최대 11건 재학습 4.81 GPU-h다. 이번 대조는 RTX 3060에서 순차로 수행한다. 노트북 예상은 대조 **{a:.2f}~{b:.2f}시간**이며 {early}~{late} KST에 끝나는 시나리오다. 채택에 따른 재실행 비용은 별도로 GeoTransolver E08만 바꾸면 {geo:.2f}시간, 모든 모델을 바꾸면 약 {limit:.2f}시간이다.

대조 시작 전 확보한 GeoTransolver 원설정의 E03·E10 소요 시간을 시드별로 따로 사용했다. 노트북의 모델별 기존 초당 처리량으로 보정하고 실측 작업 전환 중앙값 {timing["overhead_s"]:.1f}초를 각 건에 더했다. 두 속도를 가정한 시나리오이며 통계적 신뢰구간이 아니다. 다른 모델의 메시 규모별 연산량 변화, 메모리 대기, 장애에 따라 이 범위를 벗어날 수 있다. 11건의 과거 모델별 소요 시간을 추정하는 데에는 이 대조의 메시 보정을 적용하지 않았다.
"""


if __name__ == "__main__":
    path = D / "pc-forecast.json"
    result = pre()
    if path.exists():
        assert rd(path)["estimate"] == result
    else:
        assert not (
            D / "gpu" / "z29-meshgraphnet_ar-E03-control-s41" / "authorized.json"
        ).exists()
        dump(
            path,
            dict(
                at=now(),
                code=commit(),
                source=sha(__file__),
                profile=sha(OUT / "summary.json"),
                estimate=result,
            ),
        )
    print(
        {s: h["total"] for s, h in result["conditions"].items()},
        result["rerun_upper_h"],
    )
