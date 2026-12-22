"""Render a review note from verified aggregate scores. No upload of per-case rows or weights."""

from statistics import median

from report25 import LABEL, LEDGER, OUT, O, rd, sha, signed, stamp
from telemetry25 import stream

from context import V


def trims(row):
    work = O / row["id"]
    p = work / "timing22.jsonl"
    if not p.exists():
        return []
    events = [v for v in stream(p) if v["kind"] == "trim_self" and v["success"]]
    results = []
    for e in events:
        t = e["t"]
        before, after = [], []
        for d in stream(OUT / "windows.jsonl"):
            j = d["jobs"].get(row["id"], {})
            if (
                j.get("s_step")
                and j.get("stage") == "training"
                and abs(d["t"] - t) < 60
            ):
                (before if d["t"] < t else after).append(j["s_step"])
        if min(len(before), len(after)) < 6:
            continue
        results.append(
            dict(
                time=stamp(t),
                before=e["before"] / 1e6,
                after=e["after"] / 1e6,
                a=median(before),
                b=median(after),
            )
        )
    return results


def render():
    summary = rd(OUT / "summary.json")
    assert sha(OUT / "validation.csv") == summary["validation"]
    data = signed(rd(LEDGER))
    assert len(data) == summary["certified"]
    lines = [
        "## 공통 검산을 마친 동적 E08",
        "",
        "OpenCourant 동적 E08 검증 설계 14건이다. 2 ms 간격의 변형체 변위에서 케이스별 상대 L2와 성분 RMSE를 평균했다. 학습 절점별 평균은 연결이 일치하는 설계 14건을 모두 사용한다. 8,000회 고정 예산, 시드 41이며 독립 시험은 남았다. 종료 시각은 KST다. 모든 시간은 해당 장치의 값이다.",
        "",
        "| 모델 | 장치 | 종료 | 상대 L2 % | 0 예측 % | 학습 평균 % | 절점 평균 % | RMSE mm | 8,000회 판정 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    records = [r for r in data if r["track"] == "p1_dynamic" and r["ex"] == "E08"]
    for r in records:
        assert (
            r["id"] == rd(LEDGER)["jobs"][r["id"]]["spec"]["id"]
            and r["valid_cases"] == 14
        )
        model = LABEL.get(r["model"], r["model"])
        convergence = {"no_plateau_at_N": "미수렴"}.get(
            r["convergence"], r["convergence"]
        )
        lines.append(
            f"| {model} | {r['machine']} | {r['finished'] or '기존 회수'} | {r['case_pct']:.3f} | {r['zero']:.1f} | {r['train_mean']:.3f} | {r['matched_mean']:.3f} | {r['case_mm']:.3f} | {convergence} |"
        )
    lines += [
        "",
        "### 본실행 중 노트북 계측",
        "",
        "| 모델 | 훈련 초/회 | 검증 포함 경과 분 | RAM 대기 횟수 | 최대 작업 집합 GB | 최대 GPU 할당 GB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    notes = []
    for r in records:
        if r["machine"] != "RTX3060":
            continue
        k = r["id"]
        result = rd(O / k / "result.json")
        state = rd(O / k / "state.json")
        assert result["updates"] == 8000 and state["stage"] == "complete"
        model = LABEL.get(r["model"], r["model"])
        stops = rd(LEDGER)["jobs"][k]["score"]["ram_stops"]
        lines.append(
            f"| {model} | {r['seconds'] / 8000:.5f} | {r['wall_s'] / 60:.2f} | {stops} | {state['peak_working_set'] / 1e9:.3f} | {state['peak_allocated'] / 1e9:.3f} |"
        )
        events = trims(r)
        if events:
            e = events[0]
            notes.append(
                f"- {model}에서 전후 표본이 충분한 첫 자체 작업 집합 축소는 {e['time']}였다. Windows 호출 직전 {e['before']:.1f} MB에서 직후 {e['after']:.1f} MB가 됐다. 전후 각 60초의 훈련 구간 중앙값은 {e['a']:.4f} → {e['b']:.4f}초/회였다."
            )
        if r["stage"] == "investigate":
            notes.append(
                f"- {model}은 절점별 평균을 넘지 못했다. 원인 검토 전까지 다른 설계의 후속 실행은 보류한다."
            )
    lines += [
        "",
        *notes,
        "",
        "성능을 검산한 원본은 각 실행 ID의 검증 파일과 공통 채점 결과다. 통합 CSV의 행마다 실행 ID, 세션 ID, 커밋, 설정 해시, 채점 해시, 입력 및 감독 시점 수를 함께 보관한다. `tools/review25/report25.py`와 `snapshot25.py`로 집계 및 대조한다.",
    ]
    return "\n".join(lines) + "\n"


def main():
    path = V / "docs/REVIEW25.md"
    body = render()
    marker = "## 공통 검산을 마친 동적 E08"
    old = path.read_text().partition(marker)
    if old[1]:
        assert old[2].endswith("로 집계 및 대조한다.\n")
    path.write_text(old[0].rstrip() + "\n\n" + body)


if __name__ == "__main__":
    main()
