"""Owner for the approved 102-run queue. One session, two slots, no resubmission."""

import sys, math, secrets, time, datetime as dt, json, statistics
from context import V, rd, rows, sha, dump, now, table, record
from roster10 import R, P, LR, freeze, WAVES, slug
from operator8 import quota
from operator10 import submit
from dispatch10 import archive, program, PROOF, physics_bundle8
from protocol7 import require_authorized, Progress, json_sha
import data10
from timing10 import allocation_floor


def guard(name, plan, policy, seconds):
    assert (
        policy == rd(P)
        and policy["approval"]["main_runs"]
        and not policy["approval"]["restart_legacy"]
    )
    assert not (R / "STOP").exists()
    assert plan["stage"] == "main" and plan["n"] == 8000 and plan["stop_every"] == 10
    assert plan["wall_seconds"] + 330 == seconds and 1800 <= seconds <= 42000
    fixed = freeze()
    wave = plan["wave"]
    assert name == slug(wave)
    for k in ("slots", "group", "expected_s"):
        assert plan[k] == fixed["waves"][wave][k]
    assert plan["rates"] == fixed["rates"] and plan["roster"] == sha(R / "roster.json")
    assert plan["proof_sha"] == sha(PROOF)
    for q in plan["slots"]:
        for s in q:
            require_authorized(
                policy, s["model"], "main", kaggle=True, verified_stop=rd(PROOF)
            )
            assert s["rate"] == plan["rates"][s["model"]] and (
                s["seed"],
                s["updates"],
                s["batch"],
            ) == (41, 8000, 1)
    for other in R.glob("cae-main-*/attempt.json"):
        if other.parent.name != name and not (other.parent / "verified.json").exists():
            raise RuntimeError("prior job not certified")


def build(wave, seconds):
    fixed = freeze()
    config = fixed["waves"][wave]
    group = config["group"]
    files = ["src/runner10.py", "src/worker_main10.py", "src/dynamic10.py"]
    if group in ("thermal", "housing", "phone"):
        files.append("src/solid10.py")
    if group in ("side", "beam"):
        files.append("src/collision10.py")
    digest, app = archive(files)
    data, blob, members = data10.verify(group)
    plan = dict(
        **config,
        run_id=secrets.token_hex(18),
        stage="main",
        wave=wave,
        roster=sha(R / "roster.json"),
        rates=fixed["rates"],
        version=1,
        stop_every=10,
        wall_seconds=seconds - 330,
        zip_sha256=digest,
        batch=1,
        n=8000,
        policy_sha=sha(P),
        offline=physics_bundle8.confirm(),
        data=data,
        blob=blob,
        members=members,
        proof_sha=sha(PROOF),
    )
    code = program(app, "kernel_main10.py")
    compile(code, "main", "exec")
    guard(slug(wave), plan, rd(P), seconds)
    return plan, code


def verify(wave):
    folder = R / slug(wave)
    receipt = rd(folder / "run.json")
    plan = receipt["config"]["plan"]
    assert plan["slots"] == freeze()["waves"][wave]["slots"]
    assert (
        rd(folder / "terminal.json")["state"] == "complete"
        and rd(folder / "closed.json")["restored"]
    )
    assert (
        rd(folder / "remote.json")["is_private"]
        and "T4" in rd(folder / "remote.json")["machine_shape"]
    )
    dest = folder / "received"
    session = rd(dest / "complete.json")["session"]
    assert session == rd(dest / "identity.json")["session"]
    results = []
    p = rd(P)["patience"]
    for i, q in enumerate(plan["slots"]):
        assert rd(dest / f"gpu{i}/complete.json")["updates"] == len(q) * 8000
        worker = rd(dest / f"gpu{i}/identity.json")["session"]
        for s in q:
            row = rd(dest / (s["id"] + ".json"))
            assert s == row["spec"] and row["config_sha256"] == json_sha([plan, s])
            assert (
                row["session"] == session
                and row["run_id"] == plan["run_id"]
                and row["worker"] == worker
            )
            assert row["slot"] == i and row["commit"] == receipt["code"]
            assert (
                row["samples"] == row["updates"] == 8000 and row["stopped"] == "fixed_N"
            )
            assert row["checkpoint_sha256"] == sha(dest / (s["id"] + ".pt"))
            meta = rd(data10.local(plan["group"]) / (s["ex"] + ".json"))
            assert [v["id"] for v in row["validation"]] == meta["val"]
            if s["track"] in ("p1_dynamic", "p2_collision"):
                for v in row["validation"]:
                    length = meta.get("lengths", {}).get(v["id"], meta["horizon"])
                    assert v["frames"] == (
                        length // 4 if s["model"] == "meshgraphnet_ar" else length
                    )
            if s["track"] in ("p1_static", "p2_phone") or s["model"] not in (
                "figconvunet",
                "meshgraphnet",
                "transolver",
            ):
                expected_times = 8000
            else:
                from random import Random

                generator = Random(s["seed"])
                train = list(meta["train"])
                expected_times = 0
                for start in range(0, 8000, len(train)):
                    generator.shuffle(train)
                    expected_times += sum(
                        meta.get("lengths", {}).get(case, meta["horizon"])
                        for case in train[: 8000 - start]
                    )
            assert row["supervised_times"] == expected_times
            assert math.isclose(
                statistics.mean(v["rel_pct"] for v in row["validation"]),
                row["relative_pct"],
            )
            assert [t["step"] for t in row["trace"]] == list(range(200, 8001, 200))
            meter = Progress(
                **{k: p[k] for k in ("warmup", "window", "threshold_fraction")}
            )
            for t in row["trace"]:
                assert t["samples"] == t["step"] <= t[
                    "supervised_times"
                ] and math.isfinite(t["objective"])
                meter.observe(t["step"], t["relative_pct"])
                assert meter.stale == t["stale"]
            assert (
                row["convergence"] == meter.status()
                and row["best_step"] == meter.best_step
            )
            assert row["trace"][-1]["supervised_times"] == row["supervised_times"]
            results.append(
                dict(
                    **s,
                    **{
                        k: row[k]
                        for k in (
                            "samples",
                            "supervised_times",
                            "stopped",
                            "convergence",
                            "best_step",
                            "relative_pct",
                            "rmse_mm",
                            "node_rmse_mm",
                            "seconds",
                            "validation_s",
                            "final_validation_ms_per_case",
                            "peak_mib",
                            "checkpoint_sha256",
                            "commit",
                            "session",
                            "config_sha256",
                        )
                    },
                )
            )
    table(folder / "validation.csv", results)
    dump(
        folder / "verified.json",
        dict(
            at=now(),
            count=len(results),
            sha=sha(folder / "validation.csv"),
            plateau=sum(r["convergence"] == "plateau_observed" for r in results),
            independent_test=False,
        ),
    )


def wait_quota(floors):
    while not (R / "STOP").exists():
        state = quota()
        remaining = state["allowed_s"] - state["used_s"] - state["reserved_s"]
        if state["reserved_s"] > 0:
            dump(
                R / "queue.json", dict(at=now(), stage="reservation_wait", quota=state)
            )
            time.sleep(60)
            continue
        for wave, seconds in floors.items():
            if remaining >= seconds + 90:
                return wave, remaining
        needed = min(floors.values())
        reset = (
            dt.datetime.fromisoformat(state["reset"])
            .replace(tzinfo=dt.timezone.utc)
            .timestamp()
        )
        dump(
            R / "queue.json",
            dict(at=now(), stage="quota_wait", quota=state, needed=needed),
        )
        time.sleep(max(60, min(900, reset - time.time() + 15)))
    raise InterruptedError("STOP")


def ready(wave):
    group = WAVES[wave][2]
    return group == "pilots" or (data10.root(group) / "confirmed.json").exists()


def run():
    fixed = freeze()
    record(
        R / "controller",
        dict(roster=sha(R / "roster.json"), policy=sha(P), rates=sha(LR)),
    )
    while not (R / "STOP").exists():
        open_jobs = [w for w in WAVES if not (R / slug(w) / "verified.json").exists()]
        if not open_jobs:
            dump(R / "queue.json", dict(at=now(), stage="complete", count=102))
            return
        if any((R / slug(w)).exists() for w in open_jobs):
            raise RuntimeError("unresolved allocation, never automatically retry")
        available = [w for w in open_jobs if ready(w)]
        if not available:
            dump(R / "queue.json", dict(at=now(), stage="data_wait", open=open_jobs))
            time.sleep(120)
            continue
        floors = {
            name: allocation_floor(name, max(fixed["waves"][name]["expected_s"]))
            for name in available
        }
        wave, remaining = wait_quota(floors)
        cost = max(fixed["waves"][wave]["expected_s"])
        minimum = floors[wave]
        seconds = min(42000, int(remaining - 60), max(minimum, int(2.75 * cost + 1200)))
        plan, code = build(wave, seconds)
        dump(
            R / "queue.json",
            dict(at=now(), stage="dispatch", wave=wave, remaining=open_jobs),
        )
        print(now(), wave, seconds, flush=True)
        submit(
            slug(wave),
            plan,
            rd(P),
            code,
            seconds,
            data_sources=[plan["offline"]["ref"], plan["data"]["ref"]],
        )
        verify(wave)
        print(now(), wave, "verified", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["queue"]:
        try:
            run()
        except BaseException as exc:
            dump(
                R / "issue.json",
                dict(at=now(), name=type(exc).__name__, message=str(exc)[:250]),
            )
            raise
    elif sys.argv[1:2] == ["verify"]:
        verify(sys.argv[2])
