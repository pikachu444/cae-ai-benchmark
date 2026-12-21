"""Install approved offline packages from a single authenticated attachment. No PyPI requests."""


def setup_offline(root, info, allowed):
    import hashlib, zipfile, subprocess, sys, os
    from pathlib import Path

    os.environ.update(
        TORCH_COMPILE_DISABLE="1",
        WANDB_MODE="offline",
        HF_HUB_OFFLINE="1",
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    assert sys.version_info[:2] == (3, 13)
    (package,) = Path("/kaggle/input").rglob("nemo8_runtime.bin")
    assert package.stat().st_size == info["length"]
    with package.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("wrong bundle")
    if not allowed(True):
        return False
    with zipfile.ZipFile(package) as z:
        z.extractall(root)
    wheels = sorted((root / "wheels").glob("*.whl"))
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        "--no-cache-dir",
        "--no-compile",
        "--disable-pip-version-check",
        "--quiet",
        *map(str, wheels),
    ]
    with subprocess.Popen(cmd) as p:
        while True:
            try:
                if p.wait(timeout=10):
                    raise RuntimeError("offline wheel install")
                break
            except subprocess.TimeoutExpired:
                if not allowed(True):
                    p.terminate()
                    return False
    return allowed(True)
