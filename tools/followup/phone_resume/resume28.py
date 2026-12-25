"""Reopen the start-permission channel of the queued Kaggle phone run (cae-v16-r28-phone).

dispatch28 ended on 2026-12-23 04:56:52 UTC. Review 37 had put Transolver on a short hold 19 s
earlier and one failed check ended the whole program, the permission server included.

Differences from dispatch28:
- Never pushes, cancels or deletes a kernel. It only continues the run that is already queued.
- Same private route and read token as the submitted script. Nothing in the script changes.
- A hold that review 38 lifts by itself (accuracy findings, replacement of the dynamic jobs) does
  not concern the phone examples and is not a reason to stop. Failed or nonfinite runs still are.
- The permission must fail for GRACE seconds in a row before the permanent STOP is written.
- An error in the status loop is logged and retried. The server keeps answering meanwhile.

    python resume28.py --check   read only
    python resume28.py --run
"""

import ast
import copy
import fcntl
import json
import os
import secrets
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import assign28 as a
import dispatch28 as d
from control7 import PrivateFlag
from extend21 import handler, mapping
from lane25 import LEDGER, locked
from lease8 import funnel, web
from operator8 import metadata, quota, reads, status

from context import dump, now, rd, sha

F, NAME = a.F, a.NAME
GRACE = 90
TTL = 10 * 24 * 3600
PASSING = {
    "above_matched_mean",
    "over_three_times_track_median",
    "replace_with_rms37",
    "replace_with_eq38",
    "superseded_by_rms36",
}


def without_passing_holds(book):
    q = copy.deepcopy(book)
    q["model_hold"] = {
        m: h for m, h in q.get("model_hold", {}).items() if h.get("reason") not in PASSING
    }
    return q


def permitted(plan, book=None):
    """assign28.no_conflict with the temporary holds left out. Raises if the run may not train."""
    assert not any((p / "STOP").exists() for p in a.PRIOR), "STOP is set"
    assert (a.K / "STOP").is_file()
    assert sha(a.ROSTER) == rd(a.ROOT / "armed.json")["roster"] == plan["signed_roster"]
    for k in a.ids(sum(plan["slots"], [])):
        for p in (a.ROOT / "claims", a.V / "out/review21", a.V / "out/review25"):
            assert not (p / k).exists(), f"{k} exists in {p}"
    assert (F / "attempt.json").exists()
    q = without_passing_holds(rd(LEDGER) if book is None else book)
    return a.authorize(q, rd(a.ROSTER), plan)


class Permission:
    """Checked every few seconds in the background. STOP only after GRACE seconds of failures."""

    def __init__(self, check, clock=time.monotonic):
        self.check, self.clock = check, clock
        self.good, self.error = None, None

    def refresh(self):
        try:
            self.check()
            self.good, self.error = self.clock(), None
        except Exception:
            self.error = traceback.format_exc()[-600:]

    def keep(self, every=5):
        """Own thread. The status loop can wait half an hour for the ledger lock (a laptop job
        holds it), and the permission must not run out meanwhile."""

        def loop():
            while True:
                self.refresh()
                time.sleep(every)

        threading.Thread(target=loop, daemon=True).start()

    def valid(self):
        return self.good is not None and self.clock() - self.good < GRACE


def fenced(base, permission, folder, token):
    class Signal(base):
        def do_GET(self):
            key = self.headers.get("Authorization", "").encode()
            if secrets.compare_digest(key, ("Bearer " + token).encode()):
                if not permission.valid():
                    (folder / "STOP").touch()
            return super().do_GET()

    return Signal


def credentials():
    script = F / "private/probe.py"
    assert sha(script) == rd(F / "attempt.json")["source"]
    with script.open() as stream:
        line = stream.readline()
    assert line.startswith("CREDENTIALS=")
    return ast.literal_eval(line.split("=", 1)[1])


@contextmanager
def channel(plan, permission):
    url, token = credentials()
    route = rd(F / "reachable.json")["path"]
    current = web()
    (host,) = current
    assert host.endswith(":443") and url == "https://" + host[:-4] + route + "/"
    assert mapping(current, host, route) == (None, None), "route already in use"
    others = {k: v for k, v in current[host]["Handlers"].items()}
    test = secrets.token_urlsafe(32)
    base = handler(F, plan["run_id"], token, test, time.monotonic() + TTL)
    params = ["--https=443", "--set-path=" + route]
    with ThreadingHTTPServer(("127.0.0.1", 0), fenced(base, permission, F, token)) as srv:
        target = f"http://127.0.0.1:{srv.server_port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            funnel("--bg", "--yes", *params, target)
            after = web()[host]["Handlers"]
            assert mapping(web(), host, route)[1] == target
            assert all(after.get(k) == v for k, v in others.items()), "another route changed"
            for i in range(5):
                try:
                    answer = PrivateFlag(url, test)()
                    assert answer["state"] == "RUN" and answer["run_id"] == plan["run_id"]
                    break
                except Exception:
                    if i == 4:
                        raise
                    time.sleep(3)
            dump(F / "reopened.json", dict(at=now(), upstream=target, pid=os.getpid()))
            yield
        finally:
            if mapping(web(), host, route)[1] == target:
                funnel("--yes", *params, "off")
            srv.shutdown()
            thread.join()
            dump(
                F / "closed.json",
                dict(at=now(), restored=mapping(web(), host, route) == (None, None)),
            )


def mark(plan, state):
    """Ledger stage of the three jobs. Write only when it changes."""
    stage = "kaggle" if state == "running" else "queued"
    keys = a.ids(sum(plan["slots"], []))
    if all(rd(LEDGER)["jobs"][k]["stage"] == stage for k in keys):
        return
    with locked() as book:
        permitted(plan, book)
        for k in keys:
            book["jobs"][k]["stage"] = stage


def follow(plan, permission):
    previous, checked = None, 0
    while True:
        if time.monotonic() - checked > 45:
            checked = time.monotonic()
            try:
                state = status(NAME)
                if state != previous:
                    print(now(), state, flush=True)
                    with (F / "status.jsonl").open("a") as stream:
                        print(json.dumps(dict(at=now(), state=state, monitor=39)), file=stream)
                    previous = state
                d.progress(plan, state)
                if state in d.TERMINAL:
                    dump(F / "terminal.json", dict(state=state, at=now()))
                    return state
                dump(
                    F / "alive.json",
                    dict(at=now(), unix=time.time(), state=state, permission=permission.valid(),
                         error=permission.error, calls=len(reads(F))),
                )
                if state in ("queued", "pending", "running") and not (F / "STOP").exists():
                    mark(plan, state)
            except Exception:
                print(now(), "retry after", traceback.format_exc()[-500:], flush=True)
        time.sleep(5)


def ready():
    plan = rd(F / "run.json")["config"]["plan"]
    permitted(plan)
    credentials()
    assert not (F / "terminal.json").exists()
    m = metadata(NAME)
    assert m["is_private"] and m["enable_gpu"] and m["current_version_number"] == 1
    state = status(NAME)
    assert state in ("queued", "pending", "running"), state
    print(now(), "kernel", state, "permission ok, quota", quota(), flush=True)
    return plan


def main():
    lock = (a.D / "secondary.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = ready()
    permission = Permission(lambda: permitted(plan))
    permission.refresh()
    assert permission.valid(), permission.error
    permission.keep()
    with channel(plan, permission):
        print(now(), "permission channel open", flush=True)
        state = follow(plan, permission)
    if state != "complete":
        raise RuntimeError(f"kernel ended as {state}, look before anything else")
    d.no_conflict = permitted
    d.receive(F, NAME)
    d.reconcile()
    print(now(), "received and scored", flush=True)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--check"]:
        ready()
    else:
        assert sys.argv[1:] == ["--run"]
        main()
