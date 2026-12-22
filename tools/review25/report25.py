"""Live audit for existing STATUS publisher. Aggregate signed records, never score a new prediction."""

import csv
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from statistics import median

from guard24 import proof
from lane25 import JOBS, LEDGER, LITE, OUT, O
from pair_policy25 import IDS
from rules25 import next_kernel
from telemetry25 import breakdown, stream, timeslices

from context import V, commit, dump, now, rd, sha, table

Y = V / "out/review22"
STATUS = V / "out/status00-!00000000025.md"
ORDER = ("lite-5M", "geotransolver", "figconvunet", "lite-29M", "meshgraphnet_ar")
LABEL = dict(
    transolver="Transolver",
    meshgraphnet="MGN",
    geotransolver="GeoTransolver",
    figconvunet="FIGConvUNet",
    meshgraphnet_ar="MGN-AR",
)
KST = timezone(timedelta(hours=9))


def stamp(t):
    return datetime.fromtimestamp(t, KST).strftime("%m/%d %H:%M:%S")


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def signed(q):
    old = {r["id"]: r for r in rows(Y / "validation.csv")}
    result = []
    for k, v in q["jobs"].items():
        s = v["spec"]
        if s["role"] != "main" or v["stage"] not in ("verified", "investigate"):
            continue
        r = old.get(k, v.get("score"))
        assert (
            r
            and r["id"] == k
            and int(r["updates"]) == 8000
            and r["split"] == "validation"
        )
        assert (
            r["ex"] == s["ex"]
            and r["model"] == s["model"]
            and int(r["samples"]) == 8000
        )
        assert str(r["independent"]) == "False"
        p = V / "out/review16/baselines" / s["ex"]
        b = rd(p / "verified.json")
        assert sha(p / "cases.csv") == b["details"]
        if r["machine"] == "RTX3060":
            work = O / k
            validation = rd(work / "verified.json")
            if k not in old:
                assert sha(work / "verified.json") == v["score"]["verified"]
            assert validation["result"] == sha(work / "result.json")
            score = validation["scored"]
            assert score["detail"] == r["metrics_sha256"]
            assert score["config"] == r["config_sha256"]
            assert math.isclose(float(r["case_pct"]), score["case_pct"])
            end = rd(work / "result.json")["ended"]
        else:
            score = v["score"]
            assert (
                v["owner"] == "kaggle-verified"
                and score["detail"] == r["metrics_sha256"]
            )
            assert math.isclose(float(score["case_pct"]), float(r["case_pct"]))
            end = 0
        for n, x in b["scores"].items():
            assert math.isclose(float(score[n]), x, abs_tol=1e-7)
        solo = k not in IDS and str(r.get("solo", True)) == "True"
        sel = [
            "id",
            "track",
            "ex",
            "model",
            "machine",
            "session",
            "run_id",
            "commit",
            "config_sha256",
            "metrics_sha256",
            "updates",
            "samples",
            "supervised_times",
            "convergence",
            "rate",
            "split",
            "independent",
        ]
        result.append(
            dict(
                **{n: r[n] for n in sel},
                **b["scores"],
                case_pct=float(r["case_pct"]),
                case_mm=float(r["case_mm"]),
                seconds=float(r["seconds"]),
                wall_s=float(r["wall_s"]),
                solo=solo,
                time_comparable=solo,
                valid_cases=b["val"],
                finished=stamp(end) if end else "",
                stage=v["stage"],
            )
        )
    assert len(result) == len(set(r["id"] for r in result))
    return sorted(result, key=lambda r: (r["ex"], r["model"]))


def measured():
    info = {}
    for m in ORDER:
        key = JOBS[m]["id"]
        if key == LITE:
            p = V / "out/review20/lite-5M"
            d = rd(p / "result.json")
            assert d["step"] == d["samples"] == 200
            info[m] = dict(
                peak=d["peak_working_set"],
                allocated=d["peak_allocated"],
                reserved=d["peak_reserved"],
                s_step=d["seconds"] / 200,
                validation=d["validation_s"],
                min_free=d["min_available"],
                pauses=d["attempt"],
                decision="fit",
                origin="review20",
            )
        else:
            p = OUT / ("probe25-" + key)
            d = rd(p / "result.json")
            assert d["updates"] == 200 and sha(p / "run.json") == d["config_sha256"]
            info[m] = dict(
                **rd(p / "cost.json"), min_free=d["min_available"], origin="review25"
            )
    return info


def projected(q, scores, cost, clock):
    jobs = {k: v for k, v in q["jobs"].items() if v["spec"]["role"] == "main"}
    live = rd(OUT / "pc.json")
    trial = rd(OUT / "pair/status.json") if (OUT / "pair/status.json").exists() else {}
    steps = {k: r["step"] for k, r in trial.get("jobs", {}).items()}
    projected_at = {}
    ref = {}
    for m, d in cost.items():
        ref[m] = d["s_step"] + d["validation"] / 200 + 30 / 8000
    ref["meshgraphnet"] = (
        rd(V / "out/review20/meshgraphnet/result.json")["seconds"] / 200 + 0.01
    )
    ref["transolver"] = median(
        s["wall_s"] / 8000
        for s in scores
        if s["model"] == "transolver" and s["machine"] == "RTX3060" and s["solo"]
    )
    for r in scores:
        if r["machine"] == "RTX3060" and r["ex"] == "E08":
            ref[r["model"]] = r["wall_s"] / 8000
    x = live.get("state", {"step": 0})
    key = live["key"]
    if x["step"] > 0 and jobs[key]["stage"] == "training":
        steps[key] = x["step"]
        # Startup is paid once. Keep later waits and all validation in the service rate.
        model = jobs[key]["spec"]["model"]
        ready = next(
            (e["t"] for e in live["events"] if e["kind"] == "ready"),
            live["job"]["started"],
        )
        if x["step"] >= 200:
            ref[model] = max(0.001, (x["at"] - ready) / x["step"])
    size = rd(Y / "mesh/sizes.json")
    weight = defaultdict(float)
    remain = {}
    for k, v in jobs.items():
        if v["stage"] in ("verified", "investigate"):
            continue
        s = v["spec"]
        m = s["model"]
        field = (
            "nodes"
            if m in ("transolver", "geotransolver", "figconvunet")
            else "elements"
        )
        factor = max(1, size[s["ex"]][field]["mean"] / size["E08"][field]["mean"])
        n = (8000 - steps.get(k, 0)) * ref[m] * factor
        remain[k] = n
        weight[s["track"]] += n
    tick = clock
    for m in ORDER:
        k = JOBS[m]["id"]
        if k in remain and jobs[k]["owner"] == "pc":
            tick += remain[k] + 20
            projected_at[m] = stamp(tick)
    return dict(
        e08=projected_at,
        hours={k: round(v / 3600, 2) for k, v in weight.items()},
        p1_dynamic_if_continuous=stamp(clock + weight["p1_dynamic"]),
        per_update=ref,
        all_if_continuous=stamp(clock + sum(remain.values())),
        uncalibrated_other_tracks=True,
    )


def main():
    clock = time.time()
    book = rd(LEDGER)
    scores = signed(book)
    cost = measured()
    eta = projected(book, scores, cost, clock)
    ledger = [v for v in book["jobs"].values() if v["spec"]["role"] == "main"]
    assert len(ledger) == 102
    allocation = Counter((v["owner"], v["stage"]) for v in ledger)
    held = {
        v["spec"]["model"]
        for v in ledger
        if v["stage"] == "investigate" and v["spec"]["ex"] == "E08"
    }
    stop = proof()
    frames = list(stream(OUT / "windows.jsonl"))
    telemetry = {}
    for k in {key for x in frames for key in x["jobs"]}:
        # The process may show up as an "other app" during import, before its
        # first state.json. Use the sample preceding run.json, never that startup row.
        paths = [OUT / k / "started.json", OUT / k / "run.json", O / k / "run.json"]
        start = next((rd(p)["started"] for p in paths if p.exists()), None)
        telemetry[k] = timeslices(frames, k, start)
        if k in IDS and (O / k / "timing22.jsonl").exists():
            telemetry[k].update(breakdown(O / k / "timing22.jsonl"))
    trial = rd(OUT / "pair/status.json") if (OUT / "pair/status.json").exists() else {}
    table(OUT / "validation.csv", scores)
    dump(OUT / "observations.json", telemetry)
    report = dict(
        at=now(),
        code=commit(),
        source=sha(__file__),
        ledger=sha(LEDGER),
        stop=stop,
        counts={f"{a}/{b}": n for (a, b), n in allocation.items()},
        held=sorted(held),
        second=next_kernel(book),
        certified=len(scores),
        probes=cost,
        forecast=eta,
        trial=trial.get("decision"),
        validation=sha(OUT / "validation.csv"),
    )
    dump(OUT / "summary.json", report)
    head = f"### 25차 · {stamp(clock)} KST · 아래 22차 이전 배정과 예상 시각을 대체함"
    status = [
        head,
        f"- 본실행 {len(scores)}/102건 회수 및 검증셋 공통 검산. 독립 시험 전. 성능은 변형체 2 ms 간격의 설계별 평균. 시간 비교는 같은 장치의 단독 실행끼리만.",
        f"- 커널 1 {stop['state']}, 정지 플래그 원격 읽기 {stop['kernel_read']}회. 커널 2 후보 {len(report['second'])}건. 노트북 200회 적합성 통과 {sum(v['decision'] == 'fit' for v in cost.values())}/5종. 사전 메모리 하한 해제.",
        f"- 동적 E08 후속 원인 점검 대상 {', '.join(sorted(held)) or '없음'}. 두 커널의 미종료 시간 상한 합계는 잔여 쿼터에서 1시간을 뺀 값 이내로 유지.",
    ]
    if eta["e08"]:
        status += [
            "- E08 단독 실행 추정 "
            + ", ".join(f"{m} {t}" for m, t in eta["e08"].items())
            + " KST."
        ]
    if trial:
        status.append(
            f"- E02 실사용 시험 {trial['phase']}. 동시 실행 건은 시간 비교에서 제외."
        )
    status += [
        "",
        "|예제|모델|장치|상대 L2 %|0 %|학습 평균 %|절점 평균 %|RMSE mm|수렴 판정|",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in scores:
        status.append(
            f"|{r['ex']}|{LABEL.get(r['model'], r['model'])}|{r['machine']}|{r['case_pct']:.3f}|{r['zero']:.1f}|{r['train_mean']:.3f}|{r['matched_mean']:.3f}|{r['case_mm']:.3f}|{r['convergence']}|"
        )
    status.append(
        "\nE03 절점별 평균은 연결이 일치하는 설계쌍이 2개라 참고용이다. 하위 차수의 중단·대기 안내와 옛 수치는 당시 기록이다."
    )
    tmp = OUT / "status.txt"
    tmp.write_text("\n".join(status) + "\n")
    tmp.replace(STATUS)
    print(head, report["counts"], eta["e08"], eta["hours"])


if __name__ == "__main__":
    main()
