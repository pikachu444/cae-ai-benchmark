"""One private dual T4 submission, no retries, stop before dispatch and before every worker."""

import fcntl, subprocess, sys, json, time, secrets, math, datetime, traceback, hashlib
from context import V, rd, sha, dump, now, commit, record, table, rows
from assign28 import (
    F,
    K,
    R,
    D,
    NAME,
    ROSTER,
    PRIOR,
    eligible,
    capacity,
    local_sessions,
    reserve,
    no_conflict,
    allowed,
)
from lease28 import gate
from lane25 import locked, LEDGER
from operator8 import quota, metadata, status, OWNER, reads, api
from operator16 import receive
from plan16 import (
    bundle,
    code_for,
    current_code,
    PROOF,
    P,
    POLICY,
    require_authorized,
    physics_bundle8,
    data10,
    allocate,
    estimates,
    verify_hold,
)
from queue16 import verify
from routing26 import anomaly
from extend21 import TERMINAL
from protocol7 import json_sha

HERE = V / "tools/review28"
V16 = V / "out/review16"
WAIT = 48 * 3600


def sources():
    return {
        f: sha(HERE / f)
        for f in (
            "assign28.py",
            "dispatch28.py",
            "lease28.py",
            "test_k2.py",
            "start28.py",
        )
    }


def recent():
    listing = api.kernels_list(mine=True, sort_by="dateRun", page_size=25)
    assert listing and any(x.ref == OWNER + "/" + K.name for x in listing)
    # Local roster covers existing project jobs. Check other recent account activity too.
    for row in listing:
        name = row.ref.split("/")[-1]
        assert name != NAME
        if name == K.name:
            continue
        if any(
            (root / name / "terminal.json").exists()
            for root in [R, R.parent / "review9", R.parent / "review8"]
        ):
            continue
        if (
            row.last_run_time
            and (
                datetime.datetime.now(datetime.timezone.utc)
                - row.last_run_time.replace(tzinfo=datetime.timezone.utc)
            ).total_seconds()
            > 48 * 3600
        ):
            continue
        assert status(name) in TERMINAL, "unresolved other account activity"
    return True


def budget(tasks, seconds):
    caps = local_sessions(tasks)
    assert recent()
    b = quota()
    return dict(quota=b, other=caps, spare_after_reserve=capacity(b, caps, seconds))


def construct():
    assert (
        __debug__ and not F.exists() and not any((p / "STOP").exists() for p in PRIOR)
    )
    assert sha(ROSTER) == rd(ROSTER.parent / "armed.json")["roster"]
    tasks = eligible(rd(LEDGER), rd(ROSTER))
    slots, expected = allocate(tasks, estimates())
    cap = math.ceil(2.6 * max(expected) + 1450)
    base = rd(P)
    base["approval"]["max_sessions"] = 2
    verify_hold()
    digest, app = bundle()
    assert (
        digest == rd(V16 / "tests.json")["zip_sha256"]
        and current_code() == rd(V16 / "tests.json")["code"]
    )
    data, blob, members = data10.verify("phone")
    for s in tasks:
        require_authorized(
            base, s["model"], "main", kaggle=True, verified_stop=rd(PROOF)
        )
    ref = rd(V16 / "baselines/09/verified.json")
    assert data["manifest"] == ref["data"] and ref["common"] == sha(
        V / "tools/review16/shared16.py"
    )
    plan = dict(
        run_id=secrets.token_hex(18),
        wave=NAME,
        group="phone",
        stage="main",
        signed_roster=sha(ROSTER),
        slots=slots,
        expected_s=expected,
        n=8000,
        batch=1,
        machine="Kaggle T4",
        decision=28,
        revision=16,
        version=1,
        stop_every=10,
        allowed_rates={s["model"]: [s["rate"]] for s in tasks},
        geometry={},
        wall_seconds=cap - 330,
        zip_sha256=digest,
        policy_sha=json_sha(base),
        base_policy=sha(P),
        policy16=sha(POLICY),
        roster=sha(R / "roster.json"),
        sources=current_code(),
        controller=sources(),
        offline=physics_bundle8.confirm(),
        data=data,
        blob=blob,
        members=members,
        proof_sha=sha(PROOF),
    )
    pre = (
        (V / "src/control7.py").read_text()
        + "\n"
        + (V / "src/protocol7.py")
        .read_text()
        .replace("from control7 import Control, PrivateFlag", "")
    )
    program = code_for(app)
    extra = (HERE / "start28.py").read_bytes()
    extract = "            z.extractall(root)"
    child = 'str(root / "src/worker16.py")'
    assert program.count(extract) == program.count(child) == 1
    verify_entry = """
        assert hashlib.sha256(START28).hexdigest()==PLAN['controller']['start28.py']
        with (root/'src/start28.py').open('xb') as script28:
            script28.write(START28)
"""
    program = f"START28={extra!r}\n" + program.replace(
        extract, extract + verify_entry
    ).replace(child, 'str(root / "src/start28.py")')
    assert program.count("if not allowed(True):") >= 3 and "main9()" in program
    script = pre + f"\nPLAN={plan!r}\nPOLICY={base!r}\nCOMMIT={commit()!r}\n" + program
    compile(script, "probe.py", "exec")
    check = budget(tasks, cap)
    print(
        now(),
        [[(s["model"], s["ex"]) for s in slot] for slot in slots],
        expected,
        cap,
        check,
        flush=True,
    )
    return plan, base, script, cap, check


def progress(plan, state):
    lines = reads(F)
    live = [entry for entry in lines if entry["progress"]]
    step = live[-1]["progress"] if live else []
    dump(
        F / "progress.json",
        dict(
            at=now(),
            state=state,
            calls=len(lines),
            step=step,
            ack=bool(lines and lines[-1]["state"] == "STOP"),
        ),
    )
    if lines and not (F / "started.json").exists():
        dump(
            F / "started.json",
            dict(
                time_unix=lines[0]["issued_unix"] + 3,
                first=lines[0]["state"],
                run=plan["run_id"],
            ),
        )
        print(now(), "first remote check", lines[0]["state"], flush=True)


def reconcile():
    verify(NAME)
    assert all(
        rd(F / "received" / (entry["id"] + ".json"))["machine"] == "Kaggle T4"
        for entry in rows(F / "validation.csv")
    )
    plan = rd(F / "run.json")["config"]["plan"]
    scores = rows(F / "scored.csv")
    assert len(scores) == 3
    detailed = []
    with locked() as book:
        no_conflict(plan)
        for row in scores:
            k = row["id"]
            r = rd(F / "received" / (k + ".json"))
            assert (
                r["spec"] == book["jobs"][k]["spec"] and r["run_id"] == plan["run_id"]
            )
            assert row["split"] == "validation" and row["detail"] == sha(
                F / "received" / (k + ".fields.scored.csv")
            )
            result = dict(
                **row,
                machine=plan["machine"],
                session=r["session"],
                run_id=r["run_id"],
                track="p2_phone",
                commit=r["commit"],
                samples=r["samples"],
                supervised_times=r["supervised_times"],
                metrics_sha256=row["detail"],
                config_sha256=r["config_sha256"],
                independent=False,
                seconds=r["seconds"],
                wall_s=r["ended"] - r["started"],
                solo=True,
            )
            issue = anomaly(book["jobs"], k, result)
            if issue:
                book.setdefault("model_hold", {})[r["spec"]["model"]] = dict(
                    at=now(), id=k, reason=issue
                )
            book["jobs"][k].update(
                stage="verified",
                owner="kaggle-verified",
                score=result,
                investigation=issue,
            )
            work = D / "runs" / k
            work.mkdir(parents=True, exist_ok=False)
            dump(
                work / "run.json",
                dict(**r, machine=plan["machine"], scored=result, investigation=issue),
            )
            detailed.append(result)
        table(D / "validation.csv", detailed)
        book["secondary28"]["verified"] = sha(F / "verified.json")
    dump(
        D / "received.json",
        dict(
            time=now(), proof=sha(F / "verified.json"), scores=sha(D / "validation.csv")
        ),
    )


def run():
    lock = (D / "secondary.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert rd(D / "tested.json")["sources"] == sources()
    assert not subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "tools/review28/assign28.py",
            "tools/review28/lease28.py",
            "tools/review28/dispatch28.py",
            "tools/review28/test_k2.py",
        ],
        cwd=V,
    )
    plan, policy, script, cap, q = construct()
    specs = sum(plan["slots"], [])
    F.mkdir(exist_ok=False)
    path = F / "private"
    path.mkdir(mode=0o700)
    dump(F / "before.json", q)
    meta = dict(
        id=OWNER + "/" + NAME,
        title=NAME,
        code_file="probe.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=True,
        enable_tpu=False,
        enable_internet=True,
        dataset_sources=[plan["offline"]["ref"], plan["data"]["ref"]],
        competition_sources=[],
        kernel_sources=[],
    )
    dump(path / "kernel-metadata.json", meta)
    record(
        F,
        dict(
            plan=plan,
            policy=policy,
            script_body_sha256=hashlib.sha256(script.encode()).hexdigest(),
            seconds=cap,
            machine=plan["machine"],
            gpu=True,
            data_sources=meta["dataset_sources"],
        ),
    )
    with gate(plan, cap + WAIT + 900) as auth:
        full = f"CREDENTIALS={auth!r}\n" + script
        compile(full, "probe.py", "exec")
        (path / "probe.py").write_text(full)
        dump(F / "submit_budget.json", budget(specs, cap))
        with locked() as book:
            proof = reserve(book, rd(ROSTER), plan)
        assert no_conflict(plan)
        with (F / "attempt.json").open("x") as stream:
            json.dump(
                dict(
                    start=now(),
                    source=sha(path / "probe.py"),
                    meta=sha(path / "kernel-metadata.json"),
                    reservation=proof,
                ),
                stream,
            )
        assert allowed(plan)
        submitted = subprocess.run(
            [
                "kaggle",
                "kernels",
                "push",
                "-p",
                str(path),
                "-t",
                str(cap),
                "--accelerator",
                "NvidiaTeslaT4",
            ],
            capture_output=True,
            text=True,
            timeout=135,
        )
        (F / "reply.log").write_text(submitted.stdout + submitted.stderr)
        print(now(), "one push", submitted.returncode, flush=True)
        deadline = time.monotonic() + cap + WAIT
        previous = None
        while time.monotonic() < deadline:
            try:
                state = status(NAME)
            except Exception:
                state = "unknown"
            if state != previous:
                print(now(), state, flush=True)
                with (F / "status.jsonl").open("a") as stream:
                    print(json.dumps(dict(at=now(), state=state)), file=stream)
                previous = state
            progress(plan, state)
            if state in TERMINAL:
                dump(F / "terminal.json", dict(state=state, at=now()))
                break
            if state in ("queued", "pending", "running"):
                if not (F / "checked.json").exists():
                    m = metadata(NAME)
                    assert (
                        m["is_private"]
                        and m["enable_gpu"]
                        and m["machine_shape"] == "NvidiaTeslaT4"
                        and m["current_version_number"] == 1
                    )
                    dump(F / "checked.json", m)
                with locked() as book:
                    if (F / "STOP").exists():
                        pass
                    else:
                        assert allowed(plan)
                        for spec in specs:
                            book["jobs"][spec["id"]]["stage"] = (
                                "kaggle" if state == "running" else "queued"
                            )
            time.sleep(18)
        else:
            raise TimeoutError("no terminal status; never resubmit")
    receive(F, NAME)
    reconcile()


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--preflight"]:
        construct()
    elif sys.argv[1:] == ["--run"]:
        try:
            run()
        except BaseException:
            dump(
                D / ("issue-" + str(time.time_ns()) + ".json"),
                dict(at=now(), trace=traceback.format_exc()),
            )
            raise
    else:
        raise ValueError("mode")
