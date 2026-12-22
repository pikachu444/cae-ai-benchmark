"""Report mechanics diagnostics, never held-out fields or prediction scores."""

import json
import hashlib
import math
from context import V, rd, rows, sha, now, dump, commit

D = V / "out/review28"
INPUT = D / "td_inputs/96c947e82b"
JOINT = D / "td_joint/d781186201"
TARGET = V / "docs/TD28.md"


def run_identity(folder, name):
    item = rd(folder / "run.json")
    assert item["code"].startswith(folder.name)
    assert item["source"] == sha(V / "tools/review28" / name)
    config = item["config"]
    digest = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()
    assert (
        item["config_sha256"] == digest
        and config["n"] == 180
        and config["split"] == "train"
    )
    return config


def details(e):
    run_identity(INPUT, "tdinputs28.py")
    cfg = run_identity(JOINT, "tdjoint28.py")
    assert cfg["labels"] is False and cfg["train_receipt"] == sha(
        INPUT / "complete.json"
    )
    assert all(sha(V / "src" / n) == h for n, h in cfg["implementation"].items())
    part = INPUT / (e + ".json")
    meta = rd(part)
    assert (
        rd(INPUT / "complete.json")["checks"][e] == sha(part)
        and meta["trained"] is False
    )
    assert meta["checks"] == sha(INPUT / (e + ".csv")) and meta["material"] == sha(
        INPUT / (e + ".pt")
    )
    data = rows(INPUT / (e + ".csv"))
    assert len(data) == len(set(r["source"] for r in data)) == 180
    assert all(
        r["key"].startswith(e + "_train_") and float(r["min_det"]) > 0 for r in data
    )
    fixed = {int(r["free"]) for r in data}
    assert len(fixed) == 1
    dest = JOINT / e
    verdict = rd(dest / "complete.json")
    assert verdict["scored"] is False and verdict["solved"] is False
    assert verdict["work"] == sha(dest / "work.csv") and verdict["designs"] == 180
    work = rows(dest / "work.csv")
    assert len(work) == 3
    for i, w in enumerate(work, 1):
        assert i == int(w["cycle"]) and w["checkpoint"] == sha(dest / f"refresh-{i}.pt")
        assert 0 < int(w["iterations"]) <= 4 and float(w["min_J"]) > 0
        assert (
            math.isfinite(float(w["final_Nmm"]))
            and float(w["final_Nmm"]) <= float(w["initial_Nmm"]) + 1e-9
        )
    assert sum(int(w["iterations"]) for w in work) == verdict["iterations"]
    return dict(
        ex=e,
        free=fixed.pop(),
        error=meta["mapping_error_mm"],
        det=min(float(r["min_det"]) for r in data),
        nsteps=verdict["iterations"],
        rows=work,
    )


def report():
    data = [details(e) for e in ("E8", "E9")]
    result = [
        "# HiDeNN-TD 정적 제품 연결 검산",
        "",
        "각 제품의 학습 설계 180건에서 하나의 4모드 벡터 TD를 공동 최적화하는 수치 진단이다. 변위 정답을 학습에 넣지 않았다. 검증·독립 시험을 채점하지 않았으며 수렴이나 상용 HiDeNN-AI의 성능을 뜻하지 않는다.",
        "",
        "| 대상 | 학습 설계 | 비구속 자유도 | 절점 사상 최대 오차 mm | 최소 기준 야코비안 mm³ | L-BFGS 반복 | 진단 시간 초 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data:
        result.append(
            f"| {r['ex']} | 180 | {r['free']:,} | {r['error']:.5g} | {r['det']:.6g} | {r['nsteps']} | {float(r['rows'][-1]['seconds']):.1f} |"
        )
    result.extend(
        [
            "",
            "E8은 재료별 열팽창과 대칭 조건을 적용했다. E9는 각 학습 덱의 C3D10 연결, 중간 절점 좌표, 구속 집합과 방향, 재료, 압력 면을 다시 읽었다. 이전 진단에서는 시험용 보관 파일에 있는 자유도 목록을 이용했으나 이번에는 해당 파일을 열지 않았다. 압력은 매 외부 반복에서 갱신하고 선 탐색 중 고정했다. E9의 목적함수는 같은 행 안에서만 비교한다.",
            "",
            "| 제품 | 외부 반복 | 시작 목적함수 N·mm | 종료 목적함수 N·mm | 선 탐색 평가 수 | 최소 변형 야코비안 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in data:
        for v in r["rows"]:
            result.append(
                f"| {r['ex']} | {v['cycle']} | {float(v['initial_Nmm']):.8g} | {float(v['final_Nmm']):.8g} | {v['calls']} | {float(v['min_J']):.6f} |"
            )
    result.extend(
        [
            "",
            "내부 반복의 상한은 외부 반복당 4회다. 목적함수 감소와 요소 뒤집힘 여부를 검산했다. 수렴 판단에는 추가 반복에서 힘 평형과 변위 변화 확인이 필요하다. 모델 간 정확도 순위에는 넣지 않는다.",
            "",
            f"입력 검산은 `out/review28/td_inputs/{INPUT.name}`, 공동 진단은 `out/review28/td_joint/{JOINT.name}`에 보관한다. 각각 실행 코드와 설정 해시는 `run.json`에 있고, 제품별 반복 내역과 체크포인트 해시는 `work.csv`에서 확인한다.",
            "",
        ]
    )
    return "\n".join(result)


if __name__ == "__main__":
    import sys

    content = report()
    if sys.argv[1:] == ["--check"]:
        assert TARGET.read_text() == content
    else:
        assert sys.argv[1:] == ["--render"]
        TARGET.write_text(content)
        dump(
            D / "td-audit.json",
            dict(at=now(), code=commit(), source=sha(__file__), report=sha(TARGET)),
        )
