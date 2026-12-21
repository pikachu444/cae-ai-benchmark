"""Only one run, exactly two isolated child processes. No network except the existing STOP guard."""

import zipfile, base64, lzma, io, subprocess, sys, traceback
from pathlib import Path


def main9():
    work = Path.cwd()
    c = remote_control(work, PLAN, COMMIT, lambda: CREDENTIALS)
    t0 = time.monotonic()
    children = []

    def allowed(force=False):
        if time.monotonic() - t0 >= PLAN["wall_seconds"]:
            return c.stop("deadline", 0)
        return c.allow(0, force=force)

    try:
        if not allowed(True):
            return
        assert (
            PLAN["stage"] == "lr"
            and POLICY["approval"]["lr_search"]
            and not POLICY["approval"]["full_training"]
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
        (blob,) = Path("/kaggle/input").rglob("cae9_lr.bin")
        assert blob.stat().st_size == PLAN["data"]["length"]
        with blob.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest() == PLAN["data"]["sha256"]
            )
        if not allowed(True):
            return
        data = root / "cases"
        with zipfile.ZipFile(blob) as z:
            assert len(z.namelist()) == 302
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
                [sys.executable, "-Bu", str(root / "src/worker9.py")],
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
                    auth=CREDENTIALS,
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
        if all(p.poll() == 0 for p in children) and (work / "selection.json").exists():
            c.emit(dict(event="lr_complete", runs=63, control=1))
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
