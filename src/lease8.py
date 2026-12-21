"""Short-lived read-only stop signal. Optional v9 worker progress is limited to three bounded counters."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, secrets, subprocess, time, threading
from control7 import PrivateFlag
from context import dump, now


def funnel(*args):
    return subprocess.check_output(
        ["sudo", "-n", "tailscale", "funnel", *args],
        stderr=subprocess.STDOUT,
        timeout=18,
        text=True,
    )


def web():
    return json.loads(funnel("status", "--json"))["Web"]


@contextmanager
def lease(folder, run_id, ttl):
    before = web()
    (host,) = before
    assert host.endswith(":443")
    route = "/ctl-" + secrets.token_hex(14)
    token = secrets.token_urlsafe(32)
    test = secrets.token_urlsafe(32)
    until = time.monotonic() + ttl

    class Flag(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            key = self.headers.get("Authorization", "")
            if secrets.compare_digest(key.encode(), ("Bearer " + token).encode()):
                kind = "kernel"
            elif secrets.compare_digest(key.encode(), ("Bearer " + test).encode()):
                kind = "operator_test"
            else:
                self.send_error(404)
                return
            t = time.time()
            stop = (folder / "STOP").exists() or time.monotonic() >= until
            progress = None
            if folder.parent.name in ("review9", "review10"):
                import re

                stop = stop or (folder.parent / "STOP").exists()
                message = self.headers.get("X-CAE-Progress", "")
                if kind == "kernel" and re.fullmatch(
                    r"[01]/[0-9]{1,2}/[0-9]{1,4}(?:,[01]/[0-9]{1,2}/[0-9]{1,4})?",
                    message,
                ):
                    progress = [
                        list(map(int, item.split("/"))) for item in message.split(",")
                    ]
            state = "STOP" if stop else "RUN"
            info = dict(
                run_id=run_id, state=state, issued_unix=t - 3, expires_unix=t + 65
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

    with ThreadingHTTPServer(("127.0.0.1", 0), Flag) as sock:
        upstream = "http://127.0.0.1:%d" % sock.server_port
        worker = threading.Thread(target=sock.serve_forever, daemon=True)
        worker.start()
        url = "https://" + host[:-4] + route + "/"
        params = ["--https=443", "--set-path=" + route]
        try:
            funnel("--bg", "--yes", *params, upstream)
            for attempt in range(5):
                try:
                    val = PrivateFlag(url, test)()
                    assert val["run_id"] == run_id and val["state"] == "RUN"
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2)
            dump(
                folder / "reachable.json",
                dict(at=now(), path=route, upstream=upstream, expiry_s=ttl),
            )
            yield url, token
        finally:
            try:
                for name, entry in web()[host]["Handlers"].items():
                    if (
                        name.rstrip("/") == route
                        and entry.get("Proxy", "").rstrip("/") == upstream
                    ):
                        funnel("--yes", *params, "off")
                        break
                dump(folder / "closed.json", dict(at=now(), restored=before == web()))
                if before != web():
                    raise RuntimeError("check transient route removal")
            finally:
                sock.shutdown()
                worker.join()


if __name__ == "__main__":
    from context import V

    folder = V / "out/review8" / ("route_" + str(int(time.time())))
    folder.mkdir(parents=True)
    print(folder, flush=True)
    with lease(folder, "local-route-test", 30) as args:
        assert PrivateFlag(*args)()["state"] == "RUN"
        (folder / "STOP").touch()
        assert PrivateFlag(*args)()["state"] == "STOP"
    print("TLS and external stop handler ok")
