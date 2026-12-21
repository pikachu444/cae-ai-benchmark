# ruff: noqa: F821
# PLAN, CREDENTIALS, COMMIT and STOP helpers come from the private launcher preamble.
"""Only one run, exactly two isolated child processes. No network except the existing STOP guard."""

import zipfile, base64, lzma, io, subprocess, sys
from pathlib import Path


def main9():
    work = Path.cwd()
    c = remote_control(work, PLAN, COMMIT, lambda: CREDENTIALS)
    guard = Heartbeat(CREDENTIALS, work, c.run_id)
    c.reader = guard
    t0 = time.monotonic()
    children = []

    def allowed(force=False):
        if time.monotonic() - t0 >= PLAN["wall_seconds"]:
            return c.stop("deadline", 0)
        if force or c.last_poll is None or time.time() - c.last_poll >= 3:
            if not c.allow(0, force=True):
                return False
            guard.publish()
        return True

    try:
        if not allowed(True):
            return
        assert (
            (PLAN["stage"], PLAN["n"]) in (("pilot", 800), ("main", 8000))
            and POLICY["approval"]["main_runs"]
            and PLAN["revision"] == 16
            and POLICY["version"] == 10
        )
        assert PROOF["externally_verified"] and PROOF["origin"] == "kaggle_cpu"
        app = lzma.decompress(base64.b64decode(ARCHIVE))
        assert hashlib.sha256(app).hexdigest() == PLAN["zip_sha256"]
        root = Path("/kaggle/temp") / PLAN["run_id"]
        root.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(io.BytesIO(app)) as z:
            z.extractall(root)
        if not setup_offline(root, PLAN["offline"], allowed):
            return
        (blob,) = Path("/kaggle/input").rglob(PLAN["blob"])
        assert blob.stat().st_size == PLAN["data"]["length"]
        with blob.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest() == PLAN["data"]["sha256"]
            )
        if not allowed(True):
            return
        data = root / "cases"
        with zipfile.ZipFile(blob) as z:
            assert len(z.namelist()) == PLAN["members"]
            for i, name in enumerate(z.namelist()):
                if i % 10 == 0 and not allowed():
                    return
                z.extract(name, data)
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(root / "src") + os.pathsep + env.get("PYTHONPATH", ""),
            PYTHONUNBUFFERED="1",
            MKL_NUM_THREADS="1",
            WANDB_DISABLED="true",
        )
        for i in range(2):
            if not allowed(True):
                return
            p = subprocess.Popen(
                [sys.executable, "-Bu", str(root / "src/worker16.py")],
                stdin=subprocess.PIPE,
                text=True,
                env=dict(env, CUDA_VISIBLE_DEVICES=str(i)),
            )
            children.append(p)
            json.dump(
                dict(
                    plan=PLAN,
                    index=i,
                    parent=c.session,
                    commit=COMMIT,
                    data=str(data),
                    policy=POLICY,
                ),
                p.stdin,
            )
            p.stdin.close()
        while any(p.poll() is None for p in children):
            if not allowed() or any(p.poll() not in (0, None) for p in children):
                (work / "STOP").touch()
                break
            time.sleep(1)
        if all(p.poll() == 0 for p in children) and all(
            (work / f"gpu{i}/complete.json").exists() for i in range(2)
        ):
            c.emit(dict(event="main_complete", runs=sum(map(len, PLAN["slots"]))))
            (work / "complete.json").write_text(
                json.dumps(
                    dict(
                        session=c.session,
                        run_id=c.run_id,
                        commit=COMMIT,
                        elapsed=time.monotonic() - t0,
                    )
                )
            )
    finally:
        if not (work / "complete.json").exists():
            (work / "STOP").touch()
        for p in children:
            if p.poll() is None:
                p.wait(timeout=120)


main9()
