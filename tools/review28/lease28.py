"""Independent, expiring K2 control URL. Never change the K1 channel."""

from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import secrets, threading, time
from control7 import PrivateFlag
from extend21 import handler, mapping
from lease8 import web, funnel
from assign28 import F, allowed
from context import dump, now


def fenced(base, folder, plan, token):
    class Signal(base):
        def do_GET(self):
            key = self.headers.get("Authorization", "").encode()
            if secrets.compare_digest(key, ("Bearer " + token).encode()):
                # Every remote request, including main9's check before each worker.
                if not allowed(plan):
                    (folder / "STOP").touch()
            return super().do_GET()

    return Signal


@contextmanager
def gate(plan, ttl):
    before = web()
    (host,) = before
    assert host.endswith(":443")
    route = "/ctl-" + secrets.token_hex(14)
    assert mapping(before, host, route) == (None, None)
    token, test = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    run = plan["run_id"]
    base = handler(F, run, token, test, time.monotonic() + ttl)
    params = ["--https=443", "--set-path=" + route]
    with ThreadingHTTPServer(("127.0.0.1", 0), fenced(base, F, plan, token)) as srv:
        target = "http://127.0.0.1:%d" % srv.server_port
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            funnel("--bg", "--yes", *params, target)
            url = "https://" + host[:-4] + route + "/"
            assert mapping(web(), host, route)[1] == target
            for i in range(5):
                try:
                    res = PrivateFlag(url, test)()
                    assert res["state"] == "RUN" and res["run_id"] == run
                    break
                except Exception:
                    if i == 4:
                        raise
                    time.sleep(2)
            dump(
                F / "reachable.json",
                dict(at=now(), expiry_s=ttl, path=route, upstream=target),
            )
            yield url, token
        finally:
            if mapping(web(), host, route)[1] == target:
                funnel("--yes", *params, "off")
            srv.shutdown()
            thread.join()
            # A different operator can restore K1 concurrently. Check our binding alone.
            dump(
                F / "closed.json",
                dict(at=now(), restored=mapping(web(), host, route) == (None, None)),
            )
