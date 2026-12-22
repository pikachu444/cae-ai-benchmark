"""Offline rollup for the existing STATUS uploader. Read only signed validation records and sealed counts."""

import fcntl
import time
import sys
from context import rd, sha, rows, dump, now, commit, V
from global29 import D, P, verdict
from prep29 import MODELS
from assign28 import K, F
from lane25 import LEDGER
from report25 import stamp
from decision27 import decide

DEST = V / "out/status00-!00000000000029.md"
FOLDER = V.parents[1] / "Phase02/geometry_v2/out/blind28"
REFS = ("zero", "train_mean", "matched_mean")


def verified_rows(root):
    if not (root / "validation.csv").exists():
        return []
    source = rows(root / "validation.csv")
    result = []
    for line in source:
        path = root / "gpu" / line["id"]
        item = rd(path / "receipt.json")
        assert all(str(item[k]) == v for k, v in line.items())
        assert item["proof"] == sha(path / "verified.json")
        proof = rd(path / "verified.json")
        assert proof["result"] == sha(path / "result.json") and proof["config"] == sha(
            path / "run.json"
        )
        assert (
            item["updates"] == 800
            and item["role"] == "pilot"
            and item["machine"] == "RTX3060"
        )
        assert all(
            abs(item[k] - proof["scored"][k]) < 1e-7
            for k in ("case_mm", "case_pct", *REFS)
        )
        assert item["case_pct"] > 0
        result.append(item)
    return result


def lines(records):
    pairs = {}
    for r in records:
        group = pairs.setdefault((r["model"], r["ex"], r["seed"]), {})
        assert r["arm"] not in group
        group[r["arm"]] = r
    output = [
        "| 모델 | 검증 | 시드 | 원설정 % | 표준화 % | 상대 개선 % | 반경 % | 0 % | 학습 평균 % | 절점 평균 % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (m, e, s), g in pairs.items():
        a = g["control"]
        for b in g.values():
            assert all(
                a[k] == b[k] for k in ("initial", "order", "cases", "rate", *REFS)
            )

        def field(k):
            return f"{g[k]['case_pct']:.3f}" if k in g else "—"

        gain = (
            f"{100 * (1 - g['global_z']['case_pct'] / a['case_pct']):+.2f}"
            if "global_z" in g
            else "—"
        )
        output.append(
            f"| {m} | {e} | {s} | {field('control')} | {field('global_z')} | {gain} | {field('radii')} | {a['zero']:.3f} | {a['train_mean']:.3f} | {a['matched_mean']:.3f} |"
        )
    return output


def text():
    geo = verified_rows(P)
    pilots = verified_rows(D)
    if len(geo) == 12 and (D / "global.json").exists():
        decision = verdict(geo, "geotransolver", 5e-5)
        assert decision["decision"] == rd(D / "global.json")["decision"]
        r = decide(geo)
        assert r["decision"] == rd(P / "decision.json")["decision"]
        label = "반경 유지" if r["decision"] == "retain" else "반경 변경"
        if decision["decision"] == "adopt":
            label += f", 전역 표준화 채택. 다른 6종 {len(pilots)}/48건 검증"
        else:
            label += ", 전역 척도 유지. 추가 대조 조건 미충족"
    else:
        label = "최종 판정 대기"
    choices = []
    for m in MODELS:
        group = [g for g in pilots if g["model"] == m]
        if len(group) == 8 and (D / (m + ".json")).exists():
            v = verdict(group, m, group[0]["rate"])
            assert v["decision"] == rd(D / (m + ".json"))["decision"]
            choices.append(m + (" 표준화" if v["decision"] == "adopt" else " 유지"))
    q = rd(LEDGER)
    active = [a for a in q["jobs"].values() if a["spec"]["role"] == "main"]
    assert len(active) == 102
    n = sum(a["stage"] in ("verified", "investigate") for a in active)
    held = sum(a["stage"] == "investigate" for a in active)
    first, second = [rd(p / "progress.json")["state"] for p in (K, F)]
    phone = rd(V / "out/review28/sealed09.json")["result"]
    check = rd(FOLDER / "impact/received.json")
    if (FOLDER / "impact/completed.json").exists():
        phase = "해석 종료, 검산 대기"
    elif (FOLDER / "impact/launch.json").exists():
        phase = "실행권 발급, 원격 상태 별도 확인"
    else:
        phase = "E02 동시 시험 판정 후 배정"
    warning = bool(
        list(D.glob("issue-*.json")) or list((FOLDER / "impact").glob("issue-*.json"))
    )
    output = [
        "이 절은 이전 회차의 배정과 시각 추정보다 우선한다. 이전 표는 당시의 기록이다.",
        f"- 동적 GeoTransolver 대조 {len(geo)}/12건. {label}.",
        f"- 8,000회 검증 결과 {n}/102건. 이 중 이상 조사 {held}건. 구설정 전환 {len(q.get('prior29', {}))}건은 별도 보존. 독립 성능 채점 전.",
        f"- Kaggle 1 {first}, STOP 유지. Kaggle 2 {second}, 휴대폰 09 세 건. 동적 모델 표준화와 독립된 정적 경로.",
        f"- CalculiX 09 독립 해석 {phone['n']}/20건 보관, 채점 0건. OpenCourant 독립 입력 {check['checked']}/40건 검증, {phase}.",
        "- 최근 후속 경로에 오류가 기록되어 확인이 필요하다." if warning else "",
        " · ".join(choices),
        "",
        "아래는 RTX 3060, 800회 검증 변형체 변위 상대 L2다. 값이 작을수록 좋으며 개선율은 원설정 대비다. 미회수 또는 적용하지 않은 반경 변경은 —로 표시한다. E03 시드 41은 GeoTransolver 기준을 정할 때 이미 본 결과다. E03 절점 평균의 동일 연결 설계쌍은 2개뿐이다.",
        "",
        *lines(geo + pilots),
    ]
    return "\n".join(output)


def render():
    summary = text()
    if DEST.exists() and DEST.read_text().partition("\n\n")[2] == summary:
        return
    tmp = D / "live.tmp"
    tmp.write_text(f"### 입력 대조 진행 · {stamp(time.time())} KST\n\n" + summary)
    tmp.replace(DEST)
    dump(
        D / "last_status.json",
        dict(at=now(), code=commit(), source=sha(__file__), fragment=sha(DEST)),
    )
    print(now(), sha(DEST), flush=True)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--watch"], ["--check"])
    if sys.argv[1] == "--check":
        print(text().splitlines()[1])
    else:
        with (D / "progress.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while not (D / "STOP").exists():
                try:
                    render()
                except (FileNotFoundError, ValueError):
                    print(now(), "snapshot incomplete", flush=True)
                time.sleep(45)
