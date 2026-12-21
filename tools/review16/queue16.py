"""Private parity validation and main queue. Every transition needs a verified local artifact."""

from context import V, sha, commit, record, now, rd, rows, dump, table
from roster10 import R, P, WAVES
from protocol7 import json_sha, Progress
from gate16 import (
    PILOT,
    SEARCH,
    BASE,
    POLICY,
    EX,
    NEMO,
    search_names,
    first,
    decision,
    mains,
    costs,
)
from hold16 import mark, verify_hold
from local16 import D, data
from operator8 import quota
from operator16 import submit
from plan16 import build, bound, STATUS, current_code
import math, os, time, statistics, subprocess, sys

MARK = V / "out/status00-!00016b.md"
OLD = R / "cae-main-rail-v10"


def active():
    if any(p.exists() for p in (D / "STOP", R / "STOP", R.parent / "review9/STOP")):
        raise InterruptedError("STOP")
    assert rd(D / "tests.json")["code"] == current_code()
    verify_hold()


def read_only_cpu(*args):
    return subprocess.run(
        [os.environ["TORCHPY"], "-Bu", str(BASE / "score16.py"), *args],
        env=dict(
            os.environ, PYTHONPATH=os.environ["TORCHPATH"], CUDA_VISIBLE_DEVICES=""
        ),
        cwd=V,
        check=True,
    )


def verify(name):
    f = R / name
    run = rd(f / "run.json")
    plan = run["config"]["plan"]
    assert plan["wave"] == name and plan["policy16"] == sha(POLICY)
    assert (
        rd(f / "terminal.json")["state"] == "complete"
        and rd(f / "closed.json")["restored"]
    )
    remote = rd(f / "remote.json")
    assert (
        remote["is_private"]
        and remote["enable_gpu"]
        and "T4" in remote["machine_shape"]
    )
    path = f / "received"
    identity = rd(path / "identity.json")
    done = rd(path / "complete.json")
    assert (
        done["session"] == identity["session"]
        and done["run_id"] == plan["run_id"]
        and done["commit"] == run["code"]
    )
    log = []
    for i, q in enumerate(plan["slots"]):
        device = path / ("gpu" + str(i))
        terminal = rd(device / "complete.json")
        assert terminal["updates"] == len(q) * plan["n"] and terminal["jobs"] == len(q)
        worker = rd(device / "identity.json")["session"]
        for spec in q:
            r = rd(path / (spec["id"] + ".json"))
            assert r["config_sha256"] == json_sha([plan, spec]) and r["spec"] == spec
            assert (
                r["worker"] == worker
                and r["session"] == done["session"]
                and r["slot"] == i
            )
            assert r["run_id"] == done["run_id"] and r["commit"] == run["code"]
            assert r["checkpoint_sha256"] == sha(path / (spec["id"] + ".pt"))
            assert r["fields_sha256"] == sha(path / (spec["id"] + ".fields.pt"))
            assert (
                r["updates"] == r["samples"] == plan["n"] and r["stopped"] == "fixed_N"
            )
            assert [v["id"] for v in r["validation"]] == rd(
                data(spec["ex"]) / (spec["ex"] + ".json")
            )["val"]
            interval = 800 if plan["n"] == 800 else 200
            assert [v["step"] for v in r["trace"]] == list(
                range(interval, plan["n"] + 1, interval)
            )
            meter = Progress(
                **{
                    k: run["config"]["policy"]["patience"][k]
                    for k in ("warmup", "window", "threshold_fraction")
                }
            )
            for v in r["trace"]:
                assert v["samples"] == v["step"] <= v["supervised_times"]
                assert math.isfinite(v["objective"]) and math.isfinite(
                    v["relative_pct"]
                )
                meter.observe(v["step"], v["relative_pct"])
                assert meter.stale == v["stale"]
            assert (
                meter.status() == r["convergence"] and meter.best_step == r["best_step"]
            )
            assert r["trace"][-1]["supervised_times"] == r["supervised_times"]
            assert math.isclose(
                statistics.mean(v["rel_pct"] for v in r["validation"]),
                r["relative_pct"],
            )
            log.append(
                dict(
                    **spec,
                    **{
                        k: r[k]
                        for k in (
                            "commit",
                            "config_sha256",
                            "checkpoint_sha256",
                            "fields_sha256",
                            "session",
                            "samples",
                            "supervised_times",
                            "convergence",
                            "seconds",
                            "validation_s",
                            "peak_mib",
                            "relative_pct",
                            "rmse_mm",
                        )
                    },
                )
            )
    table(f / "validation.csv", log)
    read_only_cpu(name)
    assert rd(f / "rescore.json")["scores"] == sha(f / "scored.csv")
    rescored = rows(f / "scored.csv")
    assert len(log) == len(rescored)
    for original, scored in zip(log, rescored, strict=True):
        assert original["id"] == scored["id"]
        assert math.isclose(
            original["relative_pct"], float(scored["case_pct"]), rel_tol=1e-8
        )
    dump(
        f / "verified.json",
        dict(
            at=now(),
            commit=commit(),
            count=len(log),
            policy=sha(POLICY),
            original=sha(f / "validation.csv"),
            scored=sha(f / "scored.csv"),
            independent=False,
        ),
    )
    print(now(), name, "verified", len(log), flush=True)


def status(name, stage, **extra):
    dump(D / "queue.json", dict(at=now(), wave=name, stage=stage, **extra))
    print(now(), name, stage, flush=True)


def run_one(name):
    active()
    f = R / name
    if f.exists():
        raise RuntimeError("attempt already exists, automatic retry forbidden")
    need = bound(name)
    while True:
        active()
        budget = quota()
        if (
            not budget["reserved_s"]
            and budget["allowed_s"] - budget["used_s"] >= need + 90
        ):
            break
        status(name, "quota_wait", quota=budget, required_s=need)
        STATUS.write_text(
            f"### 16차 Kaggle 쿼터 대기\n- 다음 {name}. 사용 {budget['used_s'] / 3600:.2f} h, 예약 {budget['reserved_s'] / 3600:.2f} h. 재확인 예정. {now()}\n"
        )
        time.sleep(120 if budget["reserved_s"] else 600)
    plan, program, seconds = build(name)
    active()
    status(name, "dispatch", n=plan["n"], counts=list(map(len, plan["slots"])))
    submit(
        name,
        plan,
        rd(P),
        program,
        seconds,
        data_sources=[plan["offline"]["ref"], plan["data"]["ref"]],
    )
    status(name, "verify")
    verify(name)
    STATUS.write_text(
        f"### 16차 Kaggle 회수\n- {name} {sum(map(len, plan['slots']))}건 검증 변위장과 기준선 검산 완료. {now()}\n"
    )


def gate_status(outcomes, phase):
    labels = [
        f"### 16차 800회 {phase}",
        "- 공통 2 ms 검증 상대 L2(%). 각 예제에서 절점별 평균 미만이어야 본실행에 포함합니다.",
        "|모델|LR|E03|E07|E10|판정|",
        "|---|---:|---:|---:|---:|---|",
    ]
    for m in NEMO:
        r = outcomes[m]
        phase_label = (
            "통과" if r["passed"] else "추가 LR 확인" if r["search"] else "보류"
        )
        labels.append(
            "|"
            + "|".join(
                [m, str(r["rate"]), *[f"{r['scores'][e]:.4f}" for e in EX], phase_label]
            )
            + "|"
        )
    MARK.write_text("\n".join(labels) + "\n")


def run():
    assert __debug__ and rd(D / "tests.json")["pass"]
    record(
        D / "controller",
        dict(
            tests=sha(D / "tests.json"), policy=sha(POLICY), hold=sha(D / "hold.json")
        ),
    )
    status("rail", "await_v10")
    while not (
        (OLD / "verified.json").exists()
        and rd(R / "queue.json")["stage"] == "data_wait"
    ):
        active()
        if (R / "issue.json").exists():
            raise RuntimeError("inspect v10 issue")
        time.sleep(25)
    mark()
    costs()
    run_one(PILOT)
    gate_status(first(), "기존 LR 검산")
    if search_names():
        run_one(SEARCH)
    outcomes = decision()
    gate_status(outcomes, "최종 검산")
    order = list(WAVES)[4:] + list(WAVES)[:4]
    jobs = []
    for wave in order:
        for family in ("crash", "nemo"):
            selected = mains(wave, family, outcomes)
            if selected:
                jobs.append(dict(wave="cae-v16-" + family + "-" + wave, jobs=selected))
    ids = [s["id"] for row in jobs for s in row["jobs"]]
    assert len(ids) == len(set(ids)) and len(ids) <= 102
    dump(
        D / "released.json",
        dict(
            at=now(),
            policy=sha(POLICY),
            selection=outcomes,
            basis={
                k: sha(R / k / "verified.json")
                for k in [PILOT, SEARCH]
                if (R / k / "verified.json").exists()
            },
            count=len(ids),
            jobs=jobs,
        ),
    )
    for batch in jobs:
        run_one(batch["wave"])
    status("v16", "released_work_complete", count=len(ids), held=102 - len(ids))


if __name__ == "__main__":
    if sys.argv[1:] == ["queue"]:
        try:
            run()
        except BaseException as e:
            dump(
                D / "issue.json",
                dict(
                    at=now(),
                    kind=type(e).__name__,
                    note="Inspect private log. No retry.",
                ),
            )
            STATUS.write_text(
                f"### 16차 신규 배정 중지\n- {type(e).__name__}. out/review16/issue.json 확인. 자동 재제출 없음. {now()}\n"
            )
            raise
    elif sys.argv[1:] == ["legacy-rail"]:
        while not (OLD / "verified.json").exists():
            if (R / "issue.json").exists():
                raise RuntimeError("rail collection incomplete")
            time.sleep(45)
        read_only_cpu("legacy", "rail")
    else:
        raise ValueError("queue or legacy-rail")
