"""Independent acceptance checks and compact summary for the existing STATUS publisher."""

import sys, time, os
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
from context import V, rows, rd, sha, now, dump, record

D = V / "out/review32"
PRIOR = V / "out/review30/continuation"
NOTE = V / "out/status00-!0000000000000032.md"


def checked(folder, filename, field="sha"):
    assert rd(folder / "finished.json")[field] == sha(folder / filename)
    return rows(folder / filename)


def td(ex):
    (root,) = list((PRIOR / ex).glob("*/" + ex))
    complete = (root / "finished.json").exists()
    work = checked(root, "work.csv", "work") if complete else rows(root / "work.csv")
    last = work[-1]
    details = root / f"check{len(work)}.csv"
    assert (
        sha(details) == last["details"]
        and sha(root / f"weights{len(work)}.pt") == last["checkpoint"]
    )
    values = rows(details)
    assert len(values) == 180
    residual = np.array([float(v["r_ratio"]) for v in values])
    delta = np.array([float(v["delta"]) for v in values])
    n = int(np.sum((residual <= 0.01) & (delta <= 0.001)))
    assert int(last["passed"]) == n
    base = rows(V / "out/review28/td_joint/d781186201" / ex / "work.csv")
    count = sum(int(r["iterations"]) for r in base + work)
    status = "계산 중"
    if complete:
        assert (len(work) == 6 or n == 180) and rd(root / "finished.json")[
            "converged"
        ] == (n == 180)
        status = "수렴" if n == 180 else "미수렴"
    return dict(
        ex=ex,
        status=status,
        rounds=len(work),
        updates=count,
        passed=n,
        r=float(np.median(residual)),
        delta=float(np.median(delta)),
        minimum=float(residual.min()),
        maximum=float(residual.max()),
    )


def ci(x):
    x = np.asarray(x, float)
    draws = np.random.default_rng(41).choice(x, (10000, len(x)), replace=True)
    return np.percentile(draws.mean(1), [2.5, 97.5])


def validation(ex):
    folder = D / "validation" / ex
    if not (folder / "metrics.csv").exists():
        return None
    final = (folder / "finished.json").exists()
    data = checked(folder, "metrics.csv") if final else rows(folder / "metrics.csv")
    cfg = rd(folder / "run.json")["config"]
    assert [r["key"] for r in data] == cfg["val"][: len(data)] and (
        not final or len(data) == 20
    )
    valid = [r for r in data if r["status"] == "ok"]
    result = dict(count=len(data), ok=len(valid), complete=final)
    if not valid:
        return result
    for name in ["solver", "zero", "train", "matched"]:
        arr = np.array([float(x[name + "_rel_pct"]) for x in valid])
        result[name] = float(arr.mean())
        result[name + "_point"] = float(
            np.mean([float(x[name + "_point_abs_mm"]) for x in valid])
        )
        assert max(float(x[name + "_fixed_mm"]) for x in valid) == 0
        if final:
            result[name + "_ci"] = ci(arr).tolist()
    assert np.isclose(result["zero"], 100)
    result["max_residual"] = max(float(r["residual"]) for r in valid)
    result["worse"] = sum(
        float(r["solver_rel_pct"]) >= float(r["matched_rel_pct"]) for r in valid
    )
    if ex == "E9":
        result["check_N"] = max(float(r["load_check_N"]) for r in valid)
        result["min_J"] = min(float(r["min_J"]) for r in valid)
    return result


def progress(ex):
    root = D / "impact/contact" / ex
    log = (D / f"contact{ex}.log").read_text().splitlines()
    status = {}
    for line in log:
        if line.endswith(" start"):
            key = line.split()[1]
            status[key] = "시작"
        if line.startswith("time_ms="):
            status[key] = line.split()[0].split("=")[1] + " ms 경과"
    results = rows(root / "results.csv") if (root / "results.csv").exists() else []
    for r in results:
        key = r["key"]
        if r["state"] == "complete":
            assert float(r["stop_ms"]) == 60.05 and int(r["frames"]) == 120
            status[key] = "60.05 ms 완료"
        else:
            assert not r.get("history_l2_pct")
            status[key] = f"{float(r['stop_ms']):.6f} ms 실패 ({r['state']})"
    return status


def render():
    lines = ["### 32차 서버 검증 · 학습 및 검증 분할 전용", ""]
    lines += [
        "01·02 C-HiDeNN은 반복 절점의 굽힘 모서리와 중복 접촉면을 제외했다. 60.05 ms 전체 구간만 완료로 센다."
    ]
    for ex in ["01", "02"]:
        items = progress(ex)
        lines.append(
            "- " + ex + "  " + ", ".join(k + " " + v for k, v in items.items())
        )
    lines += [
        "",
        "| TD | 외력 갱신 | 누적 갱신 | 힘 잔차비 중앙값 | 변위 변화비 중앙값 | 동시 통과 | 판정 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for ex in ["E8", "E9"]:
        a = td(ex)
        lines.append(
            "| {ex} | {rounds}/6 | {updates} | {r:.5f} | {delta:.5f} | {passed}/180 | {status} |".format(
                **a
            )
        )
    lines += [
        "",
        "C-HiDeNN 정적 검증은 자유도 변위 상대 L2의 케이스 평균(%)이다. 완료 전 평균은 잠정값이다.",
        "",
        "| 예제 | 정상 / 처리 / 계획 | C-HiDeNN | 0 예측 | 학습 평균 | 절점 평균 | 지정점 z 절대오차 mm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ex in ["E8", "E9"]:
        a = validation(ex)
        if a and a["ok"]:
            lines.append(
                (
                    "| "
                    + ex
                    + " | {ok}/{count}/20 | {solver:.3f} | {zero:.1f} | {train:.3f} | {matched:.3f} | {solver_point:.6f} |"
                ).format(**a)
            )
        else:
            lines.append(
                f"| {ex} | {a['count'] if a else 0}건 처리 | 집계 전 | — | — | — | — |"
            )
    lines += [
        "",
        "09는 학습 32건의 C3D10 재번호화, 구속과 집중하중 사상을 검증했다. 휴대폰의 예측 성능은 미평가다.",
    ]
    return "\n".join(lines) + "\n"


def refresh():
    content = render()
    if not NOTE.exists() or NOTE.read_text() != content:
        path = NOTE.with_suffix(".partial")
        path.write_text(content)
        os.replace(path, NOTE)
        print(now(), "updated", sha(NOTE), flush=True)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--read"]:
        print(render())
    elif sys.argv[1:] == ["--status"]:
        record(D / "summary", dict(period=60, mode="local read only; status fragment"))
        while not (D / "STOP").exists():
            refresh()
            if all(
                (D / "impact/contact" / e / "finished.json").exists()
                for e in ["01", "02"]
            ) and all(
                validation(e)
                and validation(e)["complete"]
                and td(e)["status"] != "계산 중"
                for e in ["E8", "E9"]
            ):
                break
            time.sleep(60)
