"""Optional Windows page reclamation for this controller's own workers only.
This never grants admission, changes the RAM guard, or terminates a process.
"""

import os, sys, time, ctypes, json
from pathlib import Path
from ctypes import wintypes as win
import psutil
from stage20 import sha, read

ROOT = Path(__file__).resolve().parent
MIB = 2**20


def eligible(free, rss, until):
    return 512 * MIB <= free < 960 * MIB and rss >= 300 * MIB and until >= 2.0


def matches(args, manifest, ident):
    return (
        len(args) == 9
        and args[1:4] == ["-X", "utf8", "-Bu"]
        and Path(args[4]) == ROOT / "node21.py"
        and args[5:8] == ["worker", manifest, ident]
        and args[8].isdigit()
    )


def ours(process, manifest, config):
    ident = config["spec"]["id"]
    if not matches(process.cmdline(), manifest, ident) or process.cwd() != str(ROOT):
        return False
    for ancestor in process.parents()[:3]:
        if ancestor.cmdline()[1:] == [
            "-Bu",
            "node21.py",
            "run",
            manifest,
            ident,
            config["session"],
        ]:
            return (
                ancestor.cwd() == str(ROOT)
                and process.create_time() >= config["started"] - 1
            )
    return False


def reclaim(process, manifest, config):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [win.DWORD, win.BOOL, win.DWORD]
    kernel.OpenProcess.restype = win.HANDLE
    kernel.K32EmptyWorkingSet.argtypes = [win.HANDLE]
    kernel.CloseHandle.argtypes = [win.HANDLE]
    if not ours(process, manifest, config):
        return
    handle = kernel.OpenProcess(0x1000 | 0x0100, False, process.pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not process.is_running() or not ours(process, manifest, config):
            return
        before = process.memory_info().rss
        free = psutil.virtual_memory().available
        if not eligible(free, before, 2.0):
            return
        if not kernel.K32EmptyWorkingSet(handle):
            raise ctypes.WinError(ctypes.get_last_error())
        print(
            json.dumps(
                dict(
                    at=time.time(),
                    session=config["session"],
                    pid=process.pid,
                    free=free,
                    before=before,
                    after=process.memory_info().rss,
                )
            ),
            flush=True,
        )
    finally:
        kernel.CloseHandle(handle)


def monitor(digest):
    assert os.name == "nt" and digest == sha(ROOT / "approved21.json")
    package = read(ROOT / "approved21.json")
    assert sha(ROOT / "node21.py") == package["files"]["node21.py"]
    prev = 0
    pool = []
    refresh = 0
    jobs = package["jobs"]
    deadline = time.monotonic() + 7 * 86400
    while time.monotonic() < deadline and not any(
        (ROOT / name).exists()
        for name in ("STOP", "main21/STOP", "main21/stop_reclaim")
    ):
        now = time.monotonic()
        if now > refresh:
            pool = []
            for p in psutil.process_iter(["name"]):
                if p.info["name"] != "python.exe":
                    continue
                try:
                    args = p.cmdline()
                    if (
                        len(args) != 9
                        or args[7] not in jobs
                        or not matches(args, digest, args[7])
                    ):
                        continue
                    d = ROOT / "main21" / args[7]
                    cfg = read(d / "run.json")
                    if cfg["manifest"] != digest or cfg["spec"] != jobs[args[7]]:
                        continue
                    if not (d / "STOP").exists() and ours(p, digest, cfg):
                        pool.append((p, cfg))
                except (psutil.Error, FileNotFoundError):
                    pass
            refresh = now + (1.5 if pool else 0.9)
        for p, cfg in pool:
            try:
                if eligible(
                    psutil.virtual_memory().available, p.memory_info().rss, now - prev
                ):
                    reclaim(p, digest, cfg)
                    prev = now
            except psutil.Error:
                pass
        time.sleep(0.12 if pool else 0.5)


if __name__ == "__main__":
    import msvcrt

    assert __debug__
    with (ROOT / "reclaim21.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        monitor(sys.argv[1])
