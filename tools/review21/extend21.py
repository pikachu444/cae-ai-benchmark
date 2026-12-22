"""Continue only the existing private session's stop channel, never submit a kernel."""

import ast, copy, fcntl, json, re, secrets, threading, time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import contextmanager
from context import V, now, rd, record, sha, dump
from lease8 import web, funnel
from control7 import PrivateFlag

ROOT = V / "out/review21"
OUT = ROOT / "extension"
K = V / "out/review10/cae-v16-crash-impact"
OLD = V / "out/review16/decision/resume-issue.json"
TERMINAL = ("complete", "error", "cancelled", "cancelAcknowledged")
EXTRA = 12 * 3600


def state(folder, until):
    paths = (folder, folder.parent, folder.parent.parent / "review9", ROOT)
    return (
        "STOP"
        if time.monotonic() >= until or any((p / "STOP").exists() for p in paths)
        else "RUN"
    )


def handler(folder, rid, bearer, test, until):
    class Signal(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            key = self.headers.get("Authorization", "").encode()
            if secrets.compare_digest(key, ("Bearer " + bearer).encode()):
                kind = "kernel"
            elif secrets.compare_digest(key, ("Bearer " + test).encode()):
                kind = "operator_test"
            else:
                self.send_error(404)
                return
            message = self.headers.get("X-CAE-Progress", "")
            progress = None
            if kind == "kernel" and re.fullmatch(
                r"[01]/[0-9]{1,2}/[0-9]{1,4}(?:,[01]/[0-9]{1,2}/[0-9]{1,4})?", message
            ):
                progress = [list(map(int, s.split("/"))) for s in message.split(",")]
            t = time.time()
            info = dict(
                run_id=rid,
                state=state(folder, until),
                issued_unix=t - 3,
                expires_unix=t + 65,
            )
            with (folder / "reads.jsonl").open("a") as log:
                print(
                    json.dumps(dict(**info, kind=kind, progress=progress)),
                    file=log,
                    flush=True,
                )
            data = json.dumps(info).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, no-store, max-age=0")
            self.end_headers()
            self.wfile.write(data)

    return Signal


def mapping(config, host, route):
    pairs = [
        (key, value.get("Proxy", "").rstrip("/"))
        for key, value in config[host]["Handlers"].items()
        if key.rstrip("/") == route
    ]
    if not pairs:
        return None, None
    assert len(pairs) == 1
    return pairs[0]


@contextmanager
def continue_channel(plan, until):
    private = K / "private/probe.py"
    assert sha(private) == rd(K / "attempt.json")["source"]
    with private.open() as h:
        line = h.readline()
    assert line.startswith("CREDENTIALS=")
    url, bearer = ast.literal_eval(line.split("=", 1)[1])
    token = secrets.token_urlsafe(32)
    rid = plan["run_id"]
    reach = rd(K / "reachable.json")
    before = web()
    (host,) = before
    route = reach["path"]
    assert host.endswith(":443") and url == "https://" + host[:-4] + route + "/"
    k, old = mapping(before, host, route)
    assert old == reach["upstream"] and old.startswith("http://127.0.0.1:")
    base = copy.deepcopy(before)
    del base[host]["Handlers"][k]
    params = ["--https=443", "--set-path=" + route]
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), handler(K, rid, bearer, token, until)
    ) as server:
        upstream = "http://127.0.0.1:%s" % server.server_port
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        accepted = False
        try:
            assert state(K, until) == "RUN" and not (K / "terminal.json").exists()
            funnel("--bg", "--yes", *params, upstream)
            assert mapping(web(), host, route)[1] == upstream
            response = PrivateFlag(url, token)()
            assert response["run_id"] == rid and response["state"] == "RUN"
            accepted = True
            yield
        finally:
            # An unsuccessful preflight restores the old target, never a new public URL.
            if mapping(web(), host, route)[1] == upstream:
                if accepted:
                    funnel("--yes", *params, "off")
                else:
                    funnel("--bg", "--yes", *params, old)
            server.shutdown()
            worker.join()
            if accepted:
                restored = web() == base
                dump(
                    OUT / "closed.json",
                    dict(
                        at=now(),
                        restored=restored,
                        terminal=(K / "terminal.json").exists(),
                    ),
                )
                assert restored


def monitor(plan):
    from operator8 import status
    from plan16 import report

    # Let the original poller finish normally. Its lease cleanup cannot remove
    # the new target because it checks both the path and the prior loopback port.
    while not OLD.exists():
        time.sleep(3)
    assert not (K / "received").exists()
    lock = (K.parent / "single.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    dump(OUT / "polling.json", dict(at=now(), prior=rd(OLD)["kind"]))
    previous = None
    while not (K / "terminal.json").exists():
        try:
            current = status(K.name)
        except Exception:
            current = "unknown"
        if current != previous:
            previous = current
            with (K / "status.jsonl").open("a") as f:
                print(json.dumps(dict(at=now(), state=current, monitor=21)), file=f)
        if current in TERMINAL:
            dump(K / "terminal.json", dict(at=now(), state=current))
            break
        try:
            report(K, plan, current)
        except Exception as err:
            print("monitor", type(err).__name__, flush=True)
        time.sleep(20)
    return lock


def main():
    from operator8 import status, metadata, quota
    from operator16 import receive
    from queue16 import verify

    run = rd(K / "run.json")
    plan = run["config"]["plan"]
    info = metadata(K.name)
    initial = status(K.name)
    assert (
        initial in ("running", "queued", "pending")
        and info["is_private"]
        and info["current_version_number"] == 1
    )
    assert not OLD.exists() and not (K / "terminal.json").exists()
    assert run["config"]["seconds"] == 8462 and plan["stop_every"] == 10
    duration = EXTRA + run["config"]["seconds"] + 920
    until = time.monotonic() + duration
    deadline = (datetime.now(timezone.utc) + timedelta(seconds=duration)).isoformat()
    record(
        OUT,
        dict(
            previous=sha(K / "run.json"),
            session=info["id"],
            run_id=plan["run_id"],
            stage=initial,
            additional_wait=EXTRA,
            stop_at=deadline,
            quota=quota(),
            before=rd(K / "before.json"),
        ),
    )
    with continue_channel(plan, until):
        dump(
            OUT / "confirmed.json",
            dict(
                at=now(),
                same_run=True,
                heartbeat="RUN",
                stop_at=deadline,
                only_one_submission=True,
            ),
        )
        lock = monitor(plan)
    assert rd(OUT / "closed.json")["restored"]
    # Preserve the predecessor's intermediate cleanup receipt before reporting the final one.
    if (K / "closed.json").exists():
        (K / "closed.json").rename(OUT / "predecessor-close.json")
    dump(
        K / "closed.json",
        dict(at=now(), restored=True, extension=sha(OUT / "closed.json")),
    )
    assert not (K / "received").exists()
    receive(K, K.name)
    assert rd(K / "terminal.json")["state"] == "complete"
    verify(K.name)
    dump(OUT / "verified.json", dict(at=now(), verified=sha(K / "verified.json")))
    lock.close()


if __name__ == "__main__":
    assert __debug__
    try:
        main()
    except Exception as err:
        # Never print private URLs, authorization headers or raw network exceptions.
        import traceback

        detail = [(f.name, f.lineno) for f in traceback.extract_tb(err.__traceback__)]
        dump(OUT / "error.json", dict(at=now(), kind=type(err).__name__, frames=detail))
        print(type(err).__name__, detail)
        raise SystemExit(1)
