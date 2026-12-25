"""Retry the read-only notebook status call.

The notebook replaces state.json while it trains. A status call that opens the file at that moment
ends with PermissionError, which stopped the dispatcher on 2026-12-24 although training went on.
"""

import subprocess as sp
import time

LOST = 255  # ssh itself failed: monitor() already waits for the connection


def steady(worker, tries=6, wait=10):
    """Let `worker.inspect` fail a few times before the error counts. Nothing is started or sent."""
    plain = worker.inspect
    if getattr(plain, "steady", False):
        return worker

    def inspect(digest):
        for left in reversed(range(tries)):
            try:
                return plain(digest)
            except sp.CalledProcessError as e:
                if e.returncode == LOST or not left:
                    raise
                print("status call failed, tries left:", left, flush=True)
                time.sleep(wait)

    inspect.steady = True
    worker.inspect = inspect
    follow = worker.monitor

    def monitor(digest):
        """The notebook supervisor has the same clash (2026-12-24 22:32) and takes the training down
        with it. monitor() then resumes the same run from its last checkpoint. Other errors count."""
        for left in reversed(range(tries)):
            try:
                return follow(digest)
            except RuntimeError as e:
                if not left or not clash(worker.WAVES, digest, e):
                    raise
                print("supervisor lost to a file clash, resuming, tries left:", left, flush=True)

    worker.monitor = monitor
    return worker


def clash(waves, digest, error):
    if not str(error).startswith("supervisor exit"):
        return False
    logs = sorted(waves.glob(digest + ".*.log"), key=lambda p: int(p.name.split(".")[1]))
    text = logs[-1].read_text(errors="replace").strip() if logs else ""
    last = text.splitlines()[-1] if text else ""
    return last.startswith("PermissionError") and "state.json" in last
