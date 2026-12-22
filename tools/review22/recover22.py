"""Continue only the interrupted E01 run, from its verified 3600-update checkpoint."""

import sys, time, subprocess, psutil
from pathlib import Path
import node21
from stage20 import ROOT, read, sha
from io22 import event, history, tracked, LocalMeter, write


def recover(path):
    import msvcrt

    cfg = read(path)
    manifest = cfg["manifest"]
    job = cfg["job"]
    key = job["spec"]["id"]
    work = node21.BASE / key
    package = node21.manifest(manifest)
    assert job["spec"] == package["jobs"][key]
    assert all(sha(ROOT / n) == v for n, v in cfg["files"].items())
    with (ROOT / "worker.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        assert not psutil.pid_exists(cfg["old_pid"])
        assert (
            not (work / "result.json").exists()
            and not (work / "worker-13.log").exists()
        )
        assert all(sha(work / n) == v for n, v in cfg["previous"].items())
        assert not node21.stopped(work)
        detail = work / "recovery22"
        detail.mkdir()
        write(detail / "run.json", cfg)
        event(
            work,
            "original_pauses",
            entries=history(work),
            interrupted=read(work / "state.tmp")["at"],
        )
        prior = read(work / "state.json")
        trace = [v for v in prior["trace"] if v["step"] <= cfg["step"]]
        assert trace[-1]["step"] == 3600 and len(trace) == 18
        write(
            work / "state.json",
            dict(
                prior,
                stage="pause",
                step=3600,
                checkpoint="resume-12.pt",
                digest=cfg["previous"]["resume-12.pt"],
                trace=trace,
                validation_s=sum(v["validation_s"] for v in trace),
                elapsed=cfg["elapsed"],
                machine="RTX3060",
                reason="recover_closed_worker",
            ),
        )
        attempt = 13
        while True:
            if node21.stopped(work):
                return 76
            free = node21.available()
            if free < 768 * 2**20:
                time.sleep(2)
                continue
            with (work / f"worker-{attempt}.log").open("xb") as log:
                event(work, "launch", attempt=attempt, available=free)
                code = subprocess.run(
                    [sys.executable, "-X", "utf8", "-Bu", __file__, path, str(attempt)],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode
            if code != 75:
                return code
            assert read(work / "state.json")["stage"] == "pause"
            attempt += 1


if __name__ == "__main__":
    assert __debug__
    path = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        raise SystemExit(recover(path))
    cfg = read(path)
    work = node21.BASE / cfg["job"]["spec"]["id"]
    attempt = int(sys.argv[2])
    node21.write = tracked(work, attempt)
    node21.Meter = LocalMeter
    raise SystemExit(node21.run(work, attempt, cfg["manifest"]))
