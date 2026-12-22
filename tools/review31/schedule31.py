"""Read-only notebook planning. An event timestamp, observed power and elapsed time are distinct."""

import sys, time, fcntl
from collections import defaultdict
from context import V, now, commit, sha, rd, rows, dump, table
from power30 import (
    O,
    OUT,
    ROOT,
    P,
    D,
    stamp,
    intervals,
    verified_rows,
    stream,
    CUT,
    median,
)
from prep29 import MODELS

LOCAL = V / "out/review31"
STATUS = V / "out/status00-!00000000000030.md"
NAMES = {
    "meshgraphnet": "MGN",
    "meshgraphnet_ar": "MGN-AR",
    "geotransolver": "GeoTransolver",
    "figconvunet": "FIGConvUNet",
    "transolver": "Transolver",
    "lite-5M": "lite-5M",
    "lite-29M": "lite-29M",
}


def speed_windows(items, lo, hi):
    units = defaultdict(lambda: [0.0, 0])
    for left, right in zip(items, items[1:]):
        a, b = left["t"], right["t"]
        if b <= lo or a >= hi:
            region = "outside"
        elif a >= lo and b <= hi:
            region = "inside"
        else:
            continue
        steps = right["step"] - left["step"]
        if steps > 0:
            units[region][0] += right["elapsed"] - left["elapsed"]
            units[region][1] += steps
    return {k: dict(steps=n, seconds_per_update=t / n) for k, (t, n) in units.items()}


def benefit(heavy, light, normal_window, steps=8000):
    # Move the heavy run from a limited to an available normal slot and exchange the light run.
    # Both must fit their candidate slots. Do not infer a normal window from monitor activity.
    if normal_window <= 0:
        return 0.0
    if (
        heavy is None
        or light is None
        or normal_window < steps * max(heavy[0], light[0])
    ):
        return None
    return steps * ((heavy[1] - heavy[0]) - (light[1] - light[0]))


def still():
    events = rd(ROOT / "events.json")
    lo, hi = next((a, b) for a, b in intervals(events) if stamp(a).endswith("14:47:06"))
    split = {}
    for model, ex in (("transolver", "E07"), ("lite-5M", "E08")):
        events = stream(O / f"r16-p1_dynamic-{model}-{ex}-s41/timing22.jsonl")
        split[model] = speed_windows(
            [v for v in events if v["kind"] in ("ready", "rolling", "complete")], lo, hi
        )
    return split


def collect():
    # Mark intervals by time relative to the 16:42 observation AND the power samples.
    # Pilot controls alone define estimates, never validation L2 or selection.
    data = []
    frames = list(stream(OUT / "device.jsonl"))

    def add(w, n, m, e, arm):
        result = rd(w / "result.json")
        start = result["started"]
        finish = result.get("ended") or rd(w / "state.json")["at"]
        assert result.get("updates", result.get("step")) == n
        section = [x for x in frames if start <= x["t"] <= finish]
        draws = [
            float(x["power.draw"])
            for x in section
            if str(x.get("power.draw")).replace(".", "").isdigit()
        ]
        watts = median(draws) if draws else None
        band = (
            "earlier"
            if finish < CUT
            else "cross"
            if start < CUT
            else "51W"
            if watts is not None and 45 <= watts <= 56
            else "other"
        )
        data.append(
            dict(
                model=m,
                example=e,
                n=n,
                arm=arm,
                t=stamp(start),
                band=band,
                watts=watts,
                s_step=result["seconds"] / n,
                wall=(finish - start) / n,
                run_id=result["run_id"],
                digest=sha(w / "result.json"),
            )
        )

    for f in (V / "out/review20").glob("*/result.json"):
        add(f.parent, 200, f.parent.name, "E08", "fit")
    for f in OUT.glob("probe25-*/result.json"):
        add(f.parent, 200, rd(f)["spec"]["model"], "E08", "fit")
    for r in rows(OUT / "validation.csv"):
        if r["machine"] == "RTX3060":
            add(O / r["id"], 8000, r["model"], r["ex"], "main")
    batches = {}
    for home in (P, D):
        batch = verified_rows(home)
        batches[home.name] = len(batch)
        for item in batch:
            add(home / "gpu" / item["id"], 800, item["model"], item["ex"], item["arm"])
    return sorted(data, key=lambda x: x["t"]), batches


def summarize(records):
    bins = defaultdict(list)
    for a in records:
        if a["arm"] in ["control", "fit", "main"]:
            bins[(a["model"], a["example"], a["n"], a["band"])].append(a["s_step"])
    comparisons = []
    for m, e, n in sorted(set(k[:3] for k in bins)):
        before = bins[m, e, n, "earlier"]
        low = bins[m, e, n, "51W"]
        if not before or not low:
            continue
        comparisons.append(
            dict(
                model=m,
                ex=e,
                steps=n,
                earlier=median(before),
                limited=median(low),
                delta_s_8000=(median(low) - median(before)) * 8000,
            )
        )
    return comparisons


def report():
    records, counts = collect()
    matched = summarize(records)
    original = still()
    prior = rd(ROOT / "power.json")
    adv = benefit(None, None, 0)
    out = dict(
        at=now(),
        source=sha(__file__),
        code=commit(),
        counts=counts,
        early_event=original,
        matched=matched,
        expected_normal_s=0,
        exchange_gain_s=adv,
        changes=0,
        default="limited",
        power_snapshot=prior["at"],
    )
    table(LOCAL / "updates.csv", records)
    out["measurements"] = sha(LOCAL / "updates.csv")
    dump(LOCAL / "dispatch.json", out)
    lines = [
        "### 노트북 실측과 배정",
        "",
        "화면 절전과 전력 제한의 인과관계는 미확정이다. 전환 전은 16시 42분 28초 이전이다. 51 W 열은 이후 측정 전력 중앙값 45~56 W인 800회 원설정의 학습 초/회다. 검증·전송 시간은 제외했다.",
        "",
        "| 모델 | 전환 전 E08 200회 | 전환 전 E03 / E10 800회 | 약 51 W E03 / E10 800회 |",
        "|---|---:|---:|---:|",
    ]
    for m in ["geotransolver", *MODELS]:

        def speed(e, n, band):
            group = [
                x["s_step"]
                for x in records
                if (x["model"], x["example"], x["n"], x["band"]) == (m, e, n, band)
                and x["arm"] in ("control", "fit")
            ]
            return f"{median(group):.4f}" if group else "—"

        cells = [NAMES[m], speed("E08", 200, "earlier")]
        for band in ["earlier", "51W"]:
            cells.append(" / ".join(speed(e, 800, band) for e in ("E03", "E10")))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "전환 전 200회 측정의 전력값은 없다. 다른 예제의 초/회를 나눠 저하율로 쓰지 않는다. 전 구간을 제한 전력으로 가정하면 같은 작업의 순서만 바꿔 줄일 수 있는 누적 시간은 0분이다.",
        "",
    ]
    if "eta" in prior:
        eta = prior["eta"]
        for name, key in [("기본 약 51 W", "limited"), ("정상 전력 가정", "normal")]:
            x = eta[key]
            lines.append(
                f"- {name}에서 대조 종료 {x['pilot']}, 노트북 배정분 종료 {x['end'][0]}~{x['end'][1]} KST 예상. 산정 시각 {eta['at']} KST."
            )
        lines.append(
            "- 1칸, 독립 충돌 해석 2.5시간 포함. 정적·연구2 미실측 구간 및 재검증 대기 때문에 종료 시각은 바뀔 수 있다."
        )
    for ex in ["E8", "E9"]:
        files = list((ROOT / "continuation" / ex).glob("*/" + ex + "/work.csv"))
        if not files:
            continue
        data = rows(files[0])
        a = data[-1]
        assert sha(files[0].parent / ("check" + a["cycle"] + ".csv")) == a["details"]
        lines.append(
            f"- HiDeNN-TD {ex} 추가 {sum(int(x['iterations']) for x in data)}회, 학습 180건 중 두 수렴 조건 충족 {a['passed']}건. 초기 힘 잔차 대비 중앙값 {float(a['median_r']) * 100:.2f}%, 변위 변화 중앙값 {float(a['median_change']) * 100:.2f}%."
        )
    msg = "\n".join(lines) + "\n"
    if not STATUS.exists() or msg != STATUS.read_text():
        temp = LOCAL / "summary.tmp"
        temp.write_text(msg)
        temp.replace(STATUS)
    return out


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--once"], ["--watch"])
    with (LOCAL / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (LOCAL / "STOP").exists():
            data = report()
            print(data["at"], data["counts"], data["matched"], flush=True)
            if sys.argv[1:] == ["--once"] or (
                data["counts"]["review29"] == 48
                and "eta" not in rd(ROOT / "power.json")
            ):
                break
            time.sleep(120)
