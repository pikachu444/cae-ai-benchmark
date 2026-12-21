"""One live job and one unique attempt per private v10 session. Never resubmit on ambiguity."""

import fcntl, json, time, subprocess
from operator8 import quota, reads, status, metadata, OWNER, lease
from context import record, V, dump, rd, commit, now, sha

ROOT = V / "out/review10"


def submit(slug, plan, policy, program, seconds, *, gpu=True, data_sources=()):
    assert gpu
    assert policy == rd(V / "conf/decision_v10.json")
    assert plan["stop_every"] == 10 and plan["policy_sha"] == sha(
        V / "conf/decision_v10.json"
    )
    assert plan["batch"] == 1 and policy["approval"]["max_sessions"] == 1
    if plan["stage"] == "lr":
        from dispatch10 import guard
    else:
        from main10 import guard
    guard(slug, plan, policy, seconds)
    lock = (ROOT / "single.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for prior in [
        *ROOT.glob("cae-*/attempt.json"),
        *(ROOT.parent / "review9").glob("cae-*/attempt.json"),
    ]:
        if not (prior.parent / "terminal.json").exists():
            raise RuntimeError("previous submission unresolved")
    if (ROOT / "STOP").exists() or (ROOT.parent / "review9/STOP").exists():
        raise PermissionError("hold")
    folder = ROOT / slug
    folder.mkdir(parents=True, exist_ok=False)
    before = quota()
    dump(folder / "before.json", before)
    assert not before["reserved_s"] and (
        not gpu or before["allowed_s"] - before["used_s"] >= seconds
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
            try:
                from dispatch10 import report

                report(folder, plan, state)
            except Exception as exc:
                print("monitor", type(exc).__name__)
            time.sleep(20)
        else:
            raise TimeoutError("No confirmed endpoint. Stop lease expires.")
    receive(folder, slug)
    lock.close()


def receive(folder, slug):
    dest = folder / "received"
    subprocess.run(
        ["kaggle", "kernels", "output", OWNER + "/" + slug, "-p", str(dest)],
        check=True,
        timeout=1800,
        stdout=subprocess.DEVNULL,
    )
    after = quota()
    dump(folder / "after.json", after)
    m = metadata(slug)
    dump(folder / "remote.json", m)
    print("remote", m, "quota", after, flush=True)
    assert (
        m["is_private"]
        and m["enable_internet"]
        and not m["enable_tpu"]
        and m["current_version_number"] == 1
    )
    return dest
