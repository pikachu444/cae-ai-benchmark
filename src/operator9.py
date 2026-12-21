"""Only one new v9 session at a time. Non-retryable receipts. No main jobs."""

import fcntl, json, time, subprocess
from operator8 import quota, reads, status, receive, OWNER, lease
from context import record, V, dump, rd, commit, now, sha

ROOT = V / "out/review9"
AR = "cae-p1-ar-clock-v9"


def guard(slug, plan, policy, seconds):
    assert (
        not policy["approval"]["full_training"]
        and not policy["approval"]["restart_legacy"]
    )
    assert policy == rd(V / "conf/decision_v9.json") and plan["stop_every"] == 10
    if slug == AR:
        assert (
            plan["stage"] == "timing"
            and plan["models"] == ["meshgraphnet_ar"]
            and seconds <= 480
        )
    elif slug == "cae-p1-search-rest-v9":
        prev = ROOT / "cae-p1-search-shared-v9"
        assert (
            rd(prev / "closed.json")["restored"]
            and rd(prev / "terminal.json")["state"] == "complete"
        )
        assert rd(prev / "after.json")["reserved_s"] == 0 and plan["offset"] == 3
        assert rd(prev / "received/gpu1/issue.json")["trial"] == 3
        assert rd(prev / "received/gpu0/issue.json")["trial"] == 2
        assert sha(prev / "received/gpu0/last.pt") == plan["source_ar_sha"]
        assert plan["source_ar_sha"] == rd(ROOT / "carry/run.json")["config"]["source"]
        assert plan["slots"][0][2] == rd(ROOT / "carry/run.json")["config"]["spec"]
        for spec in [
            s for q in plan["slots"] for s in q[:3] if s != plan["slots"][0][2]
        ]:
            r = rd(prev / "received" / (spec["id"] + ".json"))
            assert (
                r["spec"] == spec and r["updates"] == 800 and len(r["validation"]) == 7
            )
        assert len(plan["slots"][0][3:]) + len(plan["slots"][1][3:]) == 57
        stopped = ROOT / "cae-p1-search-guard-v9"
        assert (
            rd(stopped / "closed.json")["restored"]
            and rd(stopped / "terminal.json")["state"] == "complete"
        )
        assert rd(stopped / "after.json")["reserved_s"] == 0
        assert not list((stopped / "received").glob("*-E*.json")) and not list(
            (stopped / "received").rglob("*.pt")
        )
        assert all(
            rd(stopped / f"received/gpu{i}/issue.json")["trial"] == 0 for i in range(2)
        )
        assert (
            rd(stopped / "received/gpu0/issue.json")["message"]
            == "control_unavailable_URLError"
        )
        assert rd(stopped / "run.json")["config"]["plan"]["slots"] == plan["slots"]
        original = ROOT / "cae-p1-search-v9"
        assert (
            rd(original / "terminal.json")["state"] == "complete"
            and rd(original / "closed.json")["restored"]
        )
        assert rd(original / "after.json")["reserved_s"] == 0
        events = list(
            map(
                json.loads,
                (original / "received/events.jsonl").read_text().splitlines(),
            )
        )
        assert [event["event"] for event in events] == ["start", "stopped"] and events[
            -1
        ]["step"] == 0
        assert not reads(original) and not any((original / "received").glob("gpu*"))
        assert rd(original / "run.json")["config"]["plan"]["slots"] == plan["slots"]
        from plan9 import slots

        assert policy["approval"]["lr_search"] and not policy["approval"]["main_runs"]
        assert (
            plan["stage"] == "lr"
            and plan["batch"] == 1
            and plan["n"] == 800
            and seconds <= 24000
        )
        expected, _ = slots(
            policy,
            {
                (n, e): 1
                for n in policy["audit_complete"]
                for e in policy["lr"]["examples"]
            },
        )
        flat = lambda x: sorted([row for q in x for row in q], key=lambda r: r["id"])
        assert len(plan["slots"]) == 2 and flat(plan["slots"]) == flat(expected)
        assert rd(ROOT / AR / "priority.json")["delta_s"] <= 1080
    else:
        raise PermissionError("only the authorized pilot")


def submit(slug, plan, policy, program, seconds, *, gpu=True, data_sources=()):
    assert gpu
    guard(slug, plan, policy, seconds)
    lock = (ROOT / "single.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for prior in ROOT.glob("cae-p1-*/attempt.json"):
        if not (prior.parent / "terminal.json").exists():
            raise RuntimeError("previous submission unresolved")
    if (ROOT / "STOP").exists():
        raise PermissionError("hold")
    folder = ROOT / slug
    folder.mkdir(parents=True, exist_ok=False)
    before = quota()
    dump(folder / "before.json", before)
    assert not before["reserved_s"] and (
        not gpu or before["allowed_s"] - before["used_s"] >= seconds * 2
    )
    print(slug, before, flush=True)
    code = commit()
    preamble = (
        (V / "src/control7.py").read_text()
        + "\n"
        + (V / "src/protocol7.py")
        .read_text()
        .replace("from control7 import Control, PrivateFlag", "")
    )
    assert "from control7" not in preamble
    script = (
        preamble
        + "\n"
        + f"PLAN={plan!r}\nPOLICY={policy!r}\nCOMMIT={code!r}\n"
        + program
    )
    record(
        folder,
        dict(
            plan=plan,
            policy=policy,
            script_body_sha256=__import__("hashlib")
            .sha256(script.encode())
            .hexdigest(),
            seconds=seconds,
            gpu=gpu,
            data_sources=data_sources,
        ),
    )
    path = folder / "private"
    path.mkdir()
    meta = dict(
        id=OWNER + "/" + slug,
        title=slug,
        code_file="probe.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=gpu,
        enable_tpu=False,
        enable_internet=True,
        dataset_sources=list(data_sources),
        competition_sources=[],
        kernel_sources=[],
    )
    dump(path / "kernel-metadata.json", meta)
    with lease(folder, plan["run_id"], seconds + 920) as args:
        full = f"CREDENTIALS={args!r}\n" + script
        compile(full, "probe.py", "exec")
        (path / "probe.py").write_text(full)
        with (folder / "attempt.json").open("x") as log:
            json.dump(
                dict(
                    start=now(),
                    source=sha(path / "probe.py"),
                    meta=sha(path / "kernel-metadata.json"),
                ),
                log,
            )
        cmd = ["kaggle", "kernels", "push", "-p", str(path), "-t", str(seconds)]
        if gpu:
            cmd += ["--accelerator", "NvidiaTeslaT4"]
        push = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=130,
        )
        (folder / "reply.log").write_text(push.stdout)
        print(
            "push exit",
            push.returncode,
            "version confirmed",
            "version 1" in push.stdout.lower(),
            flush=True,
        )
        if push.returncode and not reads(folder):
            raise RuntimeError("inspect reply and check status, no retry")
        deadline = time.monotonic() + seconds + 860
        previous = None
        while time.monotonic() < deadline:
            state = status(slug)
            if state != previous:
                print(now(), state, flush=True)
                previous = state
                with (folder / "status.jsonl").open("a") as log:
                    print(json.dumps(dict(at=now(), state=state)), file=log)
            if state in ("complete", "error", "cancelled", "cancelAcknowledged"):
                dump(folder / "terminal.json", dict(state=state, at=now()))
                break
            if plan["stage"] == "lr":
                from dispatch9 import report

                report(folder, plan, state)
            time.sleep(20 if plan["stage"] == "lr" else 6)
        else:
            raise TimeoutError("No confirmed endpoint. Stop lease expires.")
    receive(folder, slug)
    lock.close()
