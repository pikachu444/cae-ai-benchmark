"""Machine-specific run manifests and common scores. Never rewrite a signed source record."""

import json, math
from context import rd, rows, table, dump, sha, now, V
from owners21 import O, L, R, PLAN
from assign22 import Y, WANTED
from schedule19 import PREVIOUS
from queue21 import public_name
from gate16 import read_scores
from protocol7 import json_sha

PC = "RTX3060"
KG = "Kaggle T4"
D = V / "out/review20"
RUNS = Y / "runs"


def pauses(events, end):
    """Prior windows have a lower bound from checkpoint close to next log creation.
    New windows also give the full interval to resumed optimization readiness.
    """
    saved = ready = None
    wait = reload_s = error_s = 0.0
    count = old = 0
    for v in events:
        kind, t = v["kind"], v["t"]
        if kind == "original_pauses":
            count = old = len(v["entries"])
            wait = sum(b - a for _, a, b in v["entries"])
            error_s = (
                next(
                    (
                        x["t"]
                        for x in events
                        if x["kind"] == "ready" and x["attempt"] == 13
                    ),
                    end,
                )
                - v["interrupted"]
            )
        if kind == "pause":
            assert saved is None
            count += 1
            saved = t
        if kind == "launch" and saved:
            wait += t - saved
            saved = None
            ready = t
        if kind == "ready" and ready:
            reload_s += t - ready
            ready = None
    if saved:
        wait += max(0.0, end - saved)
    if ready:
        reload_s += max(0.0, end - ready)
    return dict(
        ram_stops=count,
        ram_wait_s=wait,
        ram_reload_measured_s=reload_s,
        prior_lower_bound=old,
        repair_s=error_s,
    )


def timing(job, state, events, end):
    n = state["step"]
    train = state["elapsed"]
    val = state["validation_s"]
    cost = end - job["started"]
    extra = pauses(events, end)
    return dict(
        updates=n,
        seconds=train,
        validation_s=val,
        wall_s=cost,
        compute_s_step=train / n if n else None,
        wall_s_step=cost / n if n else None,
        non_update_s=cost - train - val,
        **extra,
    )


def ensure_run(key, machine, job, source):
    assert key == job["spec"]["id"] and machine in (PC, KG)
    assert job.get("machine", machine) == machine
    path = RUNS / key / "run.json"
    entry = dict(
        job,
        machine=machine,
        source=str(source.relative_to(V)),
        source_sha256=sha(source),
    )
    if path.exists():
        assert rd(path) == entry
    else:
        dump(path, entry)
    return path


def record_validation(job, result, metrics, clock):
    key = job["spec"]["id"]
    machine = job["machine"]
    assert machine in (PC, KG)
    assert result["spec"] == job["spec"] and result["run_id"] == job["run_id"]
    assert (
        result["commit"] == job["commit"]
        and result["updates"] == job["spec"]["updates"]
    )
    assert math.isclose(
        float(metrics["case_pct"]), result["relative_pct"], rel_tol=1e-8
    )
    assert result["config_sha256"] == metrics["config"]
    assert ("3060" if machine == PC else "T4") in result["device"]
    assert clock.get("updates", result["updates"]) == result["updates"]
    clock = {k: v for k, v in clock.items() if k != "updates"}
    row = dict(
        machine=machine,
        device=result["device"],
        **job["spec"],
        **clock,
        session=result["session"],
        run_id=result["run_id"],
        commit=job["commit"],
        config_sha256=result["config_sha256"],
        samples=result["samples"],
        supervised_times=result["supervised_times"],
        convergence=result["convergence"],
        split="validation",
        case_pct=metrics["case_pct"],
        case_mm=metrics["case_mm"],
        pooled_mm=metrics["pooled_mm"],
        metrics_sha256=metrics["detail"],
        independent=False,
    )
    f = RUNS / key / "validation.csv"
    if not f.exists():
        table(f, [row])
    else:
        assert rows(f)[0] == {
            k: str(v) if v is not None else "" for k, v in row.items()
        }
    return row


def pc_entry(key, claim):
    work = O / key
    p = work / "started.json"
    if not p.exists():
        return None
    job = rd(p)
    assert job["session"] == claim["session"]
    dest = ensure_run(key, PC, job, p)
    if not claim.get("verified"):
        return None
    proof = work / "verified.json"
    assert sha(proof) == claim["verified"]
    r = rd(work / "result.json")
    events = [json.loads(x) for x in (work / "timing22.jsonl").read_text().splitlines()]
    cfg = rd(work / "run.json")
    assert cfg == job and sha(work / "run.json") == r["config_sha256"]
    clock = timing(
        job,
        dict(step=r["updates"], elapsed=r["seconds"], validation_s=r["validation_s"]),
        events,
        r["ended"],
    )
    return record_validation(rd(dest), r, rd(proof)["scored"], clock)


def kg_entries(w):
    d = R / w
    if not (d / "attempt.json").exists():
        return []
    raw = d / "run.json"
    data = rd(raw)
    plan = data["config"]["plan"]
    complete = (d / "verified.json").exists()
    scores = {r["id"]: r for r in read_scores(w)} if complete else {}
    if complete:
        assert sha(d / "validation.csv") == rd(d / "verified.json")["original"]
    batch = []
    for i, lane in enumerate(plan["slots"]):
        for s in lane:
            key = s["id"]
            assert key not in WANTED
            job = dict(
                spec=s,
                run_id=plan["run_id"],
                wave=w,
                slot=i,
                commit=data["code"],
                config_sha256=json_sha([plan, s]),
                submitted=rd(d / "attempt.json")["start"],
            )
            dest = ensure_run(key, KG, job, raw)
            if complete:
                r = rd(d / "received" / (key + ".json"))
                assert r["config_sha256"] == job["config_sha256"]
                duration = r["ended"] - r["started"]
                clock = dict(
                    seconds=r["seconds"],
                    validation_s=r["validation_s"],
                    wall_s=duration,
                    compute_s_step=r["seconds"] / r["updates"],
                    wall_s_step=duration / r["updates"],
                )
                batch.append(record_validation(rd(dest), r, scores[key], clock))
    return batch


def check_pair(a, b):
    if (
        a["machine"] != b["machine"]
        or a["ex"] != b["ex"]
        or a["updates"] != b["updates"]
        or a["role"] != b["role"]
    ):
        raise ValueError(
            "Time comparisons require the same machine, example, budget and role"
        )
    return float(a["seconds"]) / float(b["seconds"])


def sample():
    q = rd(L)
    records = []
    for key in WANTED:
        c = q["claims"][key]
        if c["owner"] == "pc":
            row = pc_entry(key, c)
            if row:
                records.append(row)
    for w in [*PREVIOUS, *map(public_name, rd(PLAN))]:
        records.extend(kg_entries(w))
    assert len(records) == len({r["id"] for r in records})
    main = [r for r in records if r["role"] == "main"]
    table(Y / "validation.csv", main)
    if len(main) != len(records):
        table(Y / "diagnostic.csv", [r for r in records if r["role"] != "main"])
    for machine, folder in [(PC, "rtx3060"), (KG, "t4")]:
        group = [r for r in main if r["machine"] == machine]
        if group:
            d = Y / folder
            d.mkdir(exist_ok=True)
            table(d / "validation.csv", group)
    dump(
        Y / "totals.json",
        dict(
            at=now(),
            verified=len(main),
            diagnostic=len(records) - len(main),
            source=sha(Y / "validation.csv"),
        ),
    )
    return main


if __name__ == "__main__":
    print("verified main", len(sample()))


def probe_rows():
    from verify20 import all_results

    output = []
    for record in all_results():
        model = record["model"]
        path = D / model
        raw = rd(path / "run.json")
        result = rd(path / "result.json")
        ident = "probe-E08-" + model
        cfg = dict(
            raw,
            machine=PC,
            role="probe",
            example="E08",
            source_sha256=sha(path / "run.json"),
        )
        dump(Y / "probes" / ident / "run.json", cfg)
        wall = result["ended"] - result["started"]
        row = dict(
            machine=PC,
            id=ident,
            model=model,
            ex="E08",
            updates=200,
            seconds=record["seconds"],
            compute_s_step=record["seconds"] / 200,
            wall_s=wall,
            wall_s_step=wall / 200,
            validation_s=result["validation_s"],
            ram_stops=len(rd(path / "attempts.json")) - 1,
            role="probe",
            run_id=result["run_id"],
            commit=raw["commit"],
        )
        table(Y / "probes" / ident / "validation.csv", [row])
        output.append(row)
    table(Y / "probes/validation.csv", output)
    return output
