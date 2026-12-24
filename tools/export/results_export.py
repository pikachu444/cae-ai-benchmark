"""Read the training books and publish one RESULTS.json next to STATUS.md on Drive.

    python results_export.py             build and publish
    python results_export.py --dry-run   build only, print the counts

Read only for everything except out/export. No test response is opened or scored: test sets appear
as counts taken from existing receipts. Unknown values are null. If the books cannot be read, the
last RESULTS.json stays and only its `export_error` field is filled.
"""

import copy
import csv
import json
import re
import subprocess as sp
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

V = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V / "src"))
from context import dump, rd, sha  # noqa: E402
from status import publish  # noqa: E402  same remote folder and check as STATUS.md

O = V / "out"
OUT = O / "export"
TARGET = OUT / "RESULTS.json"
P2 = V.parents[1] / "Phase02/geometry_v2"
FE = Path.home() / "projects/crashtral"
KST = timezone(timedelta(hours=9))
PARENT = O / "review25/owners.json"
GEO = O / "review36/main"
EQ38 = O / "review38"
CONT = O / "review34/continuation"
RECEIPTS = O / "review21"
CLOSED = ("verified", "investigate")
RUNNING = ("measuring", "profiled", "training", "parked")
KERNELS = ("cae-v16-crash-impact", "cae-v16-r28-phone")
STUDY = {"p1_dynamic": "study1_dynamic", "p1_static": "study1_static"}
FRESH = 900  # seconds after which a notebook snapshot no longer proves a live run


class Moving(Exception):
    """A book changed while it was being read."""


def kst(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        t = datetime.fromtimestamp(value, KST)
    else:
        t = datetime.fromisoformat(value)
        if t.tzinfo is None:
            raise ValueError("time without zone")
    return t.astimezone(KST).isoformat(timespec="seconds")


def clean(error):
    text = f"{type(error).__name__}: {error}".replace(str(Path.home()), "~")
    text = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b", "[address]", text)
    return re.sub(r"\S+@\S+", "[account]", text)[:400]


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---- training -------------------------------------------------------------------------------


def books():
    """Every book with its links from the original job ID to the replacement."""
    parent = rd(PARENT)
    found = {"parent": dict(path=PARENT, data=parent, links={}, setting="current", live=CONT)}
    if "revision36" in parent:
        found["geotransolver"] = dict(
            path=GEO / "owners.json", data=rd(GEO / "owners.json"),
            links=rd(GEO / "map.json"), setting="current", live=GEO)
    for model, mark in parent.get("output38", {}).items():
        if "revision" in mark:
            base = EQ38 / ("main-" + model)
            found[model] = dict(path=base / "owners.json", data=rd(base / "owners.json"),
                                links=rd(base / "map.json"), setting="eq38", live=base)
    return found


def result(key, job):
    """Score of a finished run, or None. The receipt must belong to this run."""
    folder = RECEIPTS / key
    receipt = folder / "verified.json"
    score = job.get("score")
    if not receipt.exists():
        if score:
            raise ValueError(f"{key}: score without a receipt")
        return None
    if not score and job["stage"] not in RUNNING:
        return None
    proof, run = rd(receipt), rd(folder / "result.json")
    if sha(folder / "result.json") != proof["result"] or run["run_id"] != job["run_id"]:
        raise ValueError(f"{key}: receipt does not match the run")
    if score and sha(receipt) != score["verified"]:
        raise ValueError(f"{key}: receipt does not match the book")
    scored = score or proof["scored"]
    if scored["split"] != "validation":
        raise ValueError(f"{key}: not a validation score")
    settled = bool(score) and job["stage"] in CLOSED
    return dict(
        id=key,
        steps=run["updates"],
        val_rel_l2_pct=scored["case_pct"],
        val_rmse_mm=scored["case_mm"],
        convergence=scored.get("convergence"),
        finished_at=kst(run["ended"]),
        verified_at=kst(proof["at"]),
        investigate=(job["stage"] == "investigate") if settled else None,
        investigate_reason=job.get("reason") if job["stage"] == "investigate" else None,
        ledger_settled=settled,
    )


def snapshot(book, key, job):
    """Last notebook reading of one run, or None if there is none for this run."""
    path = book["live"] / "current.json"
    if not path.exists() or not job.get("run_id"):
        return None
    now = rd(path)
    seen = now.get("states", {}).get(key)
    if not seen or not seen.get("exists") or seen["job"]["run_id"] != job["run_id"]:
        return None
    age = time.time() - datetime.fromisoformat(now["at"]).timestamp()
    return dict(step=seen["state"]["step"], stage=seen["state"]["stage"],
                active=bool(now["known"] and now["active"]) and age < FRESH,
                started_at=kst(seen["job"]["started"]), read_at=kst(now["at"]))


def row(original, first, found):
    spec = first["spec"]
    name = next((n for n, b in found.items() if original in b["links"]), "parent")
    book = found[name]
    key = book["links"].get(original, original)
    job = book["data"]["jobs"][key]
    if any(job["spec"][k] != spec[k] for k in ("track", "ex", "model", "seed", "updates")):
        raise ValueError(f"{key}: replacement of another job")
    final = result(key, job)
    old = result(original, first) if key != original else None
    live = None if final else snapshot(book, key, job)
    if final:
        status = "complete"
    elif job["stage"] in RUNNING:
        status = "running" if live and live["active"] else "assigned"
    elif job["stage"] == "diagnose" or spec["model"] in book["data"].get("model_hold", {}):
        status = "held"
    else:
        status = "waiting"
    if final:
        step = final["steps"]
    elif live:
        step = live["step"]
    else:
        step = 0 if job["stage"] == "reserved" and not job.get("run_id") else None
    shown = final or old
    fields = ("val_rel_l2_pct", "val_rmse_mm", "convergence", "finished_at", "verified_at",
              "investigate", "investigate_reason", "ledger_settled")
    return dict(
        study=STUDY.get(spec["track"], "study2"),
        track=spec["track"],
        model=spec["model"],
        example=spec["ex"],
        job_id=key,
        status=status,
        needs_rerun=bool(old and not final),
        ledger_stage=job["stage"],
        machine={"pc": "laptop", "k2": "kaggle"}.get(job["owner"], job["owner"]),
        planned_setting=book["setting"],
        steps_done=step,
        steps_planned=spec["updates"],
        # The numbers below belong to this setting. "previous" means they wait for a rerun.
        result_setting=(book["setting"] if final else "previous") if shown else None,
        **{f: shown[f] if shown else None for f in fields},
        previous_result=old if final else None,
    ), live


def training(found):
    parent = found["parent"]["data"]["jobs"]
    originals = {k: j for k, j in parent.items() if j["spec"]["role"] == "main"}
    base = {k: j for k, j in originals.items() if k in rd(CONT / "roster.json")}
    pairs = [row(k, j, found) for k, j in base.items()]
    rows = [r for r, _ in pairs]
    names = {(r["track"], r["example"], r["model"]) for r in rows}
    if len(rows) != 102 or len(names) != 102:
        raise ValueError(f"102 separate main jobs expected, {len(rows)} rows, {len(names)} names")
    order = {"study1_dynamic": 0, "study1_static": 1, "study2": 2}
    current = [dict(job_id=r["job_id"], model=r["model"], example=r["example"], study=r["study"],
                    status=r["status"], step=live["step"] if live else None,
                    steps_planned=r["steps_planned"],
                    started_at=live["started_at"] if live else None,
                    read_at=live["read_at"] if live else None)
               for r, live in pairs if r["status"] in ("running", "assigned")]
    rows.sort(key=lambda r: (order[r["study"]], r["track"], r["example"], r["model"]))

    counts = {}
    for study, total in (("study1_dynamic", 70), ("study1_static", 12), ("study2", 20)):
        part = [r for r in rows if r["study"] == study]
        if len(part) != total:
            raise ValueError(f"{study}: {len(part)} jobs, {total} expected")
        valid = sum(r["status"] == "complete" for r in part)
        redo = sum(r["needs_rerun"] for r in part)
        counts[study] = dict(
            planned=total, verified=valid + redo, previous_setting_to_rerun=redo,
            valid_complete=valid, valid_complete_pct=round(100 * valid / total, 1),
            valid_awaiting_ledger=sum(r["ledger_settled"] is False for r in part),
            investigate_in_valid=sum(r["status"] == "complete" and r["investigate"] is True
                                     for r in part),
            by_status=dict(Counter(r["status"] for r in part)))
    keys = ("planned", "verified", "previous_setting_to_rerun", "valid_complete")
    counts["total"] = {k: sum(c[k] for c in counts.values()) for k in keys}

    known = set(originals) | {n for b in found.values() for n in b["links"].values()}
    extra = extra_e02(known)
    return dict(counts=counts, rows=rows, extra_e02_runs=extra), current


def extra_e02(known):
    """The 7 runs with 52 training designs. They never count among the 102."""
    seen = {}
    paths = sorted(p for p in O.glob("review*/**/owners.json") if p.parent.name != "backup")
    for p in paths:
        for k, j in rd(p).get("jobs", {}).items():
            s = j.get("spec", {})
            if k not in known and s.get("role") == "main" and str(s.get("ex", "")).startswith("E02"):
                r = result(k, j)
                seen[k] = dict(job_id=k, model=s["model"], example=s["ex"], ledger_stage=j["stage"],
                               steps_planned=s["updates"], **(r or {}))
    return dict(planned=7, registered=len(seen), rows=list(seen.values()),
                note=None if seen else "아직 장부에 등록된 실행이 없음")


# ---- queue, Kaggle, forecast ------------------------------------------------------------------


def queue(current):
    args = sp.run(["ps", "-eo", "args"], text=True, capture_output=True, check=True).stdout
    lines = [a for a in args.splitlines() if "cycles38.py" in a and "python" in a.split(" ")[0]]
    lanes = {n: any(a.rstrip().endswith("--" + n) for a in lines) for n in ("approved", "parent")}
    finished = (EQ38 / "closure.json").exists()
    issues = sorted(EQ38.glob("issue-*.json"))
    return dict(
        alive=all(lanes.values()), finished=finished, processes=lanes,
        stop_requested=(EQ38 / "STOP").exists(),
        training_now=any(c["status"] == "running" for c in current),
        last_error_at=kst(rd(issues[-1])["at"]) if issues else None,
        note="alive는 두 배차 프로그램이 모두 켜져 있다는 뜻이며, 다음 학습으로 넘어가는 것까지 보장하지는 않음")


def kaggle(errors):
    owner = rd(O / "review10/cae-v16-crash-impact/private/kernel-metadata.json")["id"].split("/")[0]
    out = {}
    for name in KERNELS:
        out[name] = None
        try:
            r = sp.run(["kaggle", "kernels", "status", f"{owner}/{name}"], text=True,
                       capture_output=True, timeout=60)
            hit = re.search(r"KernelWorkerStatus\.(\w+)", r.stdout)
            if hit:
                out[name] = hit[1].lower()
            else:
                errors.append(dict(part="kaggle", kernel=name, error=f"no status, exit {r.returncode}"))
        except (OSError, sp.TimeoutExpired) as e:
            errors.append(dict(part="kaggle", kernel=name, error=type(e).__name__))
    return dict(checked_at=kst(time.time()), kernels=out)


def forecast(rows, lanes):
    """Cost model of review33/handoff33.hourly on the jobs that remain for the laptop."""
    if not lanes["alive"] or lanes["stop_requested"]:
        return None
    weights = rd(O / "review25/summary.json")["forecast"]["per_update"]
    sizes = rd(O / "review22/mesh/sizes.json")
    factor = rd(O / "review37/forecast.json")["factor"]
    hours, jobs = 0.0, 0
    for r in rows:
        if r["status"] == "complete" or r["machine"] != "laptop":
            continue
        if r["status"] == "held":
            return None  # nobody knows when a held job continues
        field = "nodes" if r["model"] in ("transolver", "geotransolver", "figconvunet") else "elements"
        scale = max(1.0, sizes[r["example"]][field]["mean"] / sizes["E08"][field]["mean"])
        left = r["steps_planned"] - (r["steps_done"] or 0)
        hours += scale * weights[r["model"]] * left / 3600
        jobs += 1
    end = lambda h: kst(time.time() + h * 3600)  # noqa: E731
    return dict(laptop_jobs_left=jobs, hours_regular_power=round(hours, 1),
                hours_limited_power=round(hours * factor, 1),
                end_regular_power=end(hours), end_limited_power=end(hours * factor),
                excludes="Kaggle 배정분, E02 추가 7건, 독립 시험 채점",
                assumes="노트북 한 건씩 쉬지 않고 실행. 정적과 연구2 시간은 메시 크기로 환산한 추정")


# ---- FE datasets ------------------------------------------------------------------------------


def dataset(study, name, **kw):
    base = dict(study=study, name=name, planned=None, completed=None, failed=None, excluded=None,
                not_returned=None, completed_at=None, sealed_test=False, source=None, note=None)
    unknown = set(kw) - set(base)
    if unknown:
        raise ValueError(unknown)
    return dict(base, **kw)


def fe_study1():
    plan = Counter(r["run_id"][:3] for r in table(FE / "crashbench/sims/batch_plan.csv"))
    good = Counter(r["run_id"][:3] for r in table(V / "conf/index.csv"))
    bad = Counter(r["run_id"][:3] for r in table(V / "conf/excluded.csv"))
    recovered = {}
    for p in (O / "recovery").glob("E*.json"):
        ex = p.name[:3]
        recovered[ex] = max(recovered.get(ex, 0), p.stat().st_mtime)
    out = []
    for ex in sorted(plan):
        first = next(line for line in (FE / f"data_v1/raw/DONE_{ex}").read_text().splitlines()
                     if line.startswith("date:"))
        at = datetime.fromisoformat(first.split(":", 1)[1].strip()).timestamp()
        done = good[ex] + bad[ex]
        out.append(dataset(
            "study1_dynamic", ex, planned=plan[ex], completed=done, excluded=bad[ex],
            not_returned=plan[ex] - done, completed_at=kst(max(at, recovered.get(ex, 0))),
            source="batch_plan.csv, conf/index.csv, conf/excluded.csv, DONE_" + ex,
            note="완료 시각은 노트북 결과를 넘겨받은 시각. 계획에 있으나 넘어오지 않은 건의 사유는 "
                 "서버에 기록이 없음" if plan[ex] > done else "완료 시각은 노트북 결과를 넘겨받은 시각"))
    return out


def fe_rest():
    extra = table(V / "fe/study1/extra_e02_index.csv")
    e8 = rd(FE / "comparison/work/stores/E8_chip_package_warpage/index.json")["runs"]
    e9 = table(O / "E9_nlgeom_h160/index.csv")
    out = [
        dataset("study1_dynamic", "E02 저각도 추가", planned=12, completed=len(extra),
                excluded=sum(bool(r["reasons"]) for r in extra),
                source="fe/study1/extra_e02_index.csv, docs/PROTOCOL38.md",
                note="학습용. 완료 시각은 서버에 기록이 없음"),
        dataset("study1_static", "E8", completed=len(e8), source="E8 index.json",
                note="계획 건수와 완료 시각은 서버에 기록이 없음"),
        dataset("study1_static", "E9 NLGEOM", planned=240, completed=len(e9),
                completed_at=kst(rd(O / "E9_nlgeom_h160/complete.json")["at"]),
                source="E9_nlgeom_h160/index.csv, docs/PLAN_v2.md"),
    ]
    split = Counter((r["case"], r["split"]) for r in table(P2 / "conf/split.csv"))
    for part, folder in (("train", "pc_01"), ("val", "pc_val10")):
        checks = [rd(p) for p in (P2 / "out" / folder).glob("G*/verified.json")]
        for case in ("01", "02"):
            mine = [c for c in checks if c["case"].startswith("G" + case)]
            out.append(dataset(
                "study2", f"{case} {part}", planned=split[case, part],
                completed=sum(c["completed"] for c in mine),
                failed=sum(not c["completed"] for c in mine),
                excluded=sum(c["completed"] and not c["accepted"] for c in mine),
                completed_at=kst(max(c["at"] for c in mine)) if mine else None,
                source=f"{folder}/*/verified.json"))
    blind = rd(P2 / "out/blind28/impact/completed.json")
    groups = ("interp", "extra", "structure")
    for case in ("01", "02"):
        out.append(dataset(
            "study2", f"{case} test", planned=sum(split[case, g] for g in groups),
            completed=sum(k.startswith("G" + case) for k in blind["finished"]),
            completed_at=kst(blind["sealed_at"]), sealed_test=True,
            source="blind28/impact/completed.json", note="봉인된 시험 자료. 건수만 옮김"))
    phone = table(P2 / "out/phone10/checked.csv")
    for part in ("train", "val"):
        out.append(dataset("study2", f"09 {part}", planned=split["09", part],
                           completed=sum(r["split"] == part for r in phone),
                           completed_at=kst((P2 / "out/phone10/complete.json").stat().st_mtime),
                           source="phone10/checked.csv"))
    seal = rd(O / "review28/sealed09.json")
    out.append(dataset("study2", "09 test", planned=sum(split["09", g] for g in groups),
                       completed=seal["result"]["n"], completed_at=kst(seal["at"]), sealed_test=True,
                       source="review28/sealed09.json", note="봉인된 시험 자료. 건수만 옮김"))
    return out


# ---- one consistent reading -------------------------------------------------------------------


def build():
    found = books()
    stamps = {b["path"]: b["path"].stat().st_mtime_ns for b in found.values()}
    train, current = training(found)
    if any(p.stat().st_mtime_ns != t for p, t in stamps.items()) or set(books()) != set(found):
        raise Moving("a book changed during the reading")
    errors = []

    def part(name, work):
        try:
            return work()
        except Exception as e:  # a side part must not hide the training results
            errors.append(dict(part=name, error=clean(e)))
            return None

    lanes = part("queue", lambda: queue(current))
    data = (part("fe_study1", fe_study1) or []) + (part("fe_rest", fe_rest) or [])
    return dict(
        schema=1,
        generated_at=kst(time.time()),
        ledger_changed_at=kst(max(stamps.values()) / 1e9),
        export_error=None,
        read_errors=errors,
        definitions=dict(
            verified="검산까지 끝난 본학습 수. 이전 설정 결과를 포함하며 같은 모델과 예제는 한 번만 셈",
            previous_setting_to_rerun="이전 설정으로 끝나 새 설정으로 다시 돌릴 수",
            valid_complete="현재 비교 조건으로 끝난 수. investigate와 장부 반영 대기를 포함",
            investigate="기준보다 오차가 커서 원인 확인이 필요한 결과. 비교에서 빼지 않음",
            val_rel_l2_pct="검증 설계별 상대 L2의 평균(%). 독립 시험이 아님",
            val_rmse_mm="검증 설계별 RMSE의 평균(mm)",
            result_setting="current 처음 설정 그대로, 또는 GeoTransolver의 채택된 설정. eq38 12월 24일 통일 설정. "
                           "previous 새 설정으로 바뀌기 전 결과",
            null="모르거나 기록이 없는 값"),
        training=train,
        current=current,
        queue=lanes,
        kaggle=part("kaggle", lambda: kaggle(errors)),
        forecast=part("forecast", lambda: lanes and forecast(train["rows"], lanes)),
        fe_datasets=data,
    )


def read(tries=5, wait=6):
    for left in reversed(range(tries)):
        try:
            return build()
        except Exception:
            if not left:
                raise
            time.sleep(wait)


def main(dry):
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        new = read()
    except Exception as e:
        traceback.print_exc()
        if not dry and TARGET.exists():
            old = copy.deepcopy(rd(TARGET))
            old["export_error"] = dict(at=kst(time.time()), error=clean(e))
            dump(TARGET, old)
            publish(TARGET, TARGET.name)
        return 1
    if dry:
        dump(OUT / "dry.json", new)
    else:
        dump(TARGET, new)
        publish(TARGET, TARGET.name)
    print(new["generated_at"], json.dumps(new["training"]["counts"], ensure_ascii=False),
          "errors:", new["read_errors"], flush=True)
    return 0


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--dry-run"])
    sys.exit(main(bool(sys.argv[1:])))
