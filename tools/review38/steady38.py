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
    return worker
