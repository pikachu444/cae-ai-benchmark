"""One-shot authorized probes only. No queue, model training workflow or retries on submission."""

import json, os, subprocess, sys, time, secrets
from context import V, P, commit, record, rd, dump, sha, now
from lease8 import lease
from kaggle import api
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelRequest,
    ApiGetKernelSessionStatusRequest,
)
from control7 import PrivateFlag

ROOT = V / "out/review8"
OWNER = "pikachu444"
CPU = "cae-p1-stop-proof-v8"


def quota():
    with api.build_kaggle_client() as client:
        q = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
    g = q.gpu_quota
    return dict(
        at=now(),
        used_s=g.time_used.total_seconds(),
        reserved_s=g.time_reserved.total_seconds(),
        allowed_s=g.total_time_allowed.total_seconds(),
        reset=q.quota_refresh_time.isoformat(),
    )


def metadata(slug):
    req = ApiGetKernelRequest()
    req.user_name = OWNER
    req.kernel_slug = slug
    with api.build_kaggle_client() as client:
        m = client.kernels.kernels_api_client.get_kernel(req).metadata
    return {
        key: getattr(m, key)
        for key in (
            "id",
            "ref",
            "is_private",
            "enable_gpu",
            "enable_tpu",
            "enable_internet",
            "current_version_number",
            "machine_shape",
        )
    }


def status(slug):
    result = subprocess.run(
        ["kaggle", "kernels", "status", OWNER + "/" + slug], text=True, capture_output=True, timeout=50
    )
    if result.returncode != 0:
        return "unknown"
    for key in ("complete", "error", "cancelAcknowledged", "cancelled", "running", "queued", "pending"):
        if key.lower() in result.stdout.lower():
            return key
    return "unknown"


def reads(folder):
    path = folder / "reads.jsonl"
    return (
        [x for x in map(json.loads, path.read_text().splitlines()) if x["kind"] == "kernel"]
        if path.exists()
        else []
    )


def receive(folder, slug):
    dest = folder / "received"
    subprocess.run(
        ["kaggle", "kernels", "output", OWNER + "/" + slug, "-p", str(dest)],
        check=True,
        timeout=115,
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


def verify_cpu(folder):
    dest = folder / "received"
    m = rd(folder / "remote.json")
    assert m["is_private"] and not m["enable_gpu"] and not m["enable_tpu"]
    before, after = [rd(folder / (tag + ".json")) for tag in ("before", "after")]
    assert before["used_s"] == after["used_s"] and before["reserved_s"] == after["reserved_s"] == 0
    assert before["reset"] == after["reset"]
    result = rd(dest / "termination.json")
    ident = rd(dest / "identity.json")
    counter = rd(dest / "counter.json")
    signal = rd(folder / "STOP")
    got = reads(folder)
    assert result["reason"] == "operator_stop" and 0 < result["steps"] < 50
    assert result["session"] == ident["session"] and ident["commit"] == rd(folder / "run.json")["code"]
    assert ident["run_id"] == result["run_id"] == rd(folder / "run.json")["config"]["plan"]["run_id"]
    assert (
        counter["devices"] == []
        and counter["count"] == result["steps"]
        and counter["sum"] == sum(range(1, result["steps"] + 1))
    )
    assert (
        got[0]["state"] == "RUN"
        and got[-1]["state"] == "STOP"
        and all(r["run_id"] == result["run_id"] for r in got)
    )
    assert got[0]["issued_unix"] + 3 <= signal["unix"] <= got[-1]["issued_unix"] + 3
    assert rd(folder / "terminal.json")["state"] == "complete" and rd(folder / "closed.json")["restored"]
    proof = dict(
        origin="kaggle_cpu",
        reason=result["reason"],
        externally_verified=True,
        run_id=result["run_id"],
        session=result["session"],
        artifact_sha256=sha(dest / "termination.json"),
        gpu_delta_s=after["used_s"] - before["used_s"],
        steps=result["steps"],
        remote=m,
        stop_unix=signal["unix"],
        read_unix=got[-1]["issued_unix"] + 3,
    )
    dump(folder / "verified.json", proof)
    print("confirmed", proof, flush=True)
    return proof


def cpu_stop(folder):
    first = None
    while not (folder / "terminal.json").exists():
        events = reads(folder)
        if events and first is None:
            first = time.monotonic()
        if first and time.monotonic() - first >= 4:
            if not (folder / "STOP").exists():
                dump(folder / "STOP", dict(unix=time.time(), source="oracle", at=now()))
            print("External STOP issued from Oracle after live RUN", flush=True)
            return
        time.sleep(0.25)


def submit(slug, plan, policy, program, seconds, *, gpu=False, data_sources=()):
    import threading

    assert not policy["approval"]["full_training"] and not policy["approval"]["restart_legacy"]
    assert (
        gpu
        and plan["stage"] == "timing"
        and seconds <= 1450
        and slug in ("cae-p1-lite-clock-v8", "cae-p1-physics-clock-v8")
    ) or (not gpu and slug == CPU and plan["stage"] == "cpu_stop" and seconds <= 180)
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
        + (V / "src/protocol7.py").read_text().replace("from control7 import Control, PrivateFlag", "")
    )
    assert "from control7" not in preamble
    script = preamble + "\n" + f"PLAN={plan!r}\nPOLICY={policy!r}\nCOMMIT={code!r}\n" + program
    record(
        folder,
        dict(
            plan=plan,
            policy=policy,
            script_body_sha256=__import__("hashlib").sha256(script.encode()).hexdigest(),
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
                    start=now(), source=sha(path / "probe.py"), meta=sha(path / "kernel-metadata.json")
                ),
                log,
            )
        cmd = ["kaggle", "kernels", "push", "-p", str(path), "-t", str(seconds)]
        if gpu:
            cmd += ["--accelerator", "NvidiaTeslaT4"]
        if not gpu:
            threading.Thread(target=cpu_stop, args=(folder,), daemon=True).start()
        push = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=130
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
            time.sleep(6)
        else:
            raise TimeoutError("No confirmed endpoint. Stop lease expires.")
    receive(folder, slug)
    if not gpu:
        verify_cpu(folder)


if __name__ == "__main__":
    if sys.argv[1] == "cpu":
        policy = rd(V / "conf/decision_v7.json")
        policy["approval"]["kaggle_cpu"] = True
        plan = dict(stage="cpu_stop", run_id=secrets.token_hex(18), model="synthetic_counter", version=1)
        submit(CPU, plan, policy, (V / "src/probe8_cpu.py").read_text(), 180)
    elif sys.argv[1] == "verify":
        verify_cpu(ROOT / CPU)
