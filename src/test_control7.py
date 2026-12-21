"""Local CPU rehearsal. An independent TLS listener changes the flag during synthetic updates."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from context import V, rd, dump, record, sha, commit
from control7 import Control
from protocol7 import budget, select_rate, fixed_updates, require_authorized, guarded_run

SETTINGS = V / "conf/decision_v7.json"


def lease(run_id="local-only", now=None):
    now = time.time() if now is None else now
    return dict(run_id=run_id, state="RUN", issued_unix=now, expires_unix=now + 60)


@contextlib.contextmanager
def server(directory, token):
    key = directory / "key"
    cert = directory / "cert"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-days",
            "1",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    class Flag(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != "/control" or self.headers.get("Authorization") != "Bearer " + token:
                self.send_error(403)
                return
            value = rd(directory / "flag.json")
            self.server.checks.append(value["state"])
            response = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Flag) as sock:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        sock.socket = context.wrap_socket(sock.socket, server_side=True)
        client = ssl.create_default_context(cafile=str(cert))
        sock.checks = []
        worker = threading.Thread(target=sock.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
        worker.start()
        try:
            yield ("https://127.0.0.1:%d/control" % sock.server_port, token, client), sock.checks
        finally:
            sock.shutdown()
            worker.join()


class StopTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.policy = rd(SETTINGS)
        self.stdout = io.StringIO()
        self.enterContext(contextlib.redirect_stdout(self.stdout))

    def control(self):
        ctrl = Control(self.temp / "ctrl", "local-only", "test", "config")
        ctrl.reader = lease
        return ctrl

    def test_01_https_operator_stop(self):
        evidence = self.temp / "evidence"
        if os.getenv("LOCAL_CONTROL7_PROOF") == "1":
            evidence = V / "out/review7/control_test" / commit()[:12]
            record(
                evidence,
                dict(
                    origin="oracle_loopback",
                    policy=sha(SETTINGS),
                    control=sha(V / "src/control7.py"),
                    protocol=sha(V / "src/protocol7.py"),
                    request_at=7,
                ),
            )
        token = secrets.token_hex(32)
        flag = self.temp / "flag.json"
        dump(flag, lease())
        calls = []

        def counter(batch, total):
            self.assertEqual((batch, total), (1, 50))

            def update(step):
                calls.append(step)
                if step == 7:
                    dump(flag, {"state": "STOP", "run_id": "local-only"})
                return True

            def save(result):
                dump(evidence / "counter.json", dict(last_step=calls[-1], sum=sum(calls)))

            return update, None, save

        plan = dict(
            stage="cpu_stop", run_id="local-only", model="synthetic_counter", version="oracle-https-test"
        )
        with (
            server(self.temp, token) as (login, checks),
            patch.dict(os.environ, {"KAGGLE_SECRET_DO_NOT_LOG": token}),
        ):
            result = guarded_run(
                evidence, self.policy, plan, commit(), lambda: login, counter, kaggle=False
            )
        self.assertEqual(calls, list(range(1, 11)))
        self.assertEqual(checks, ["RUN", "STOP"])
        self.assertEqual(result["reason"], "operator_stop")
        self.assertEqual(rd(evidence / "counter.json"), dict(last_step=10, sum=55))
        self.assertEqual(rd(evidence / "termination.json"), result)
        self.assertEqual(rd(evidence / "identity.json")["session"], result["session"])
        self.assertNotIn(token, self.stdout.getvalue() + (evidence / "events.jsonl").read_text())
        dump(
            evidence / "check.json",
            dict(
                origin="oracle_loopback", requested=7, last=10, checks=checks, step11=False, kaggle=False
            ),
        )

    def test_02_bad_flags(self):
        for index, flag in enumerate(
            [
                None,
                {},
                lease("wrong"),
                dict(lease(), state="unknown"),
                dict(lease(), issued_unix=0),
                dict(lease(), expires_unix=0),
                dict(lease(), expires_unix=float("nan")),
            ]
        ):
            ctrl = Control(self.temp / str(index), "local-only", "test", "config")
            ctrl.reader = lambda: flag
            self.assertFalse(ctrl.allow(0))
            ctrl.reader = lease
            self.assertFalse(ctrl.allow(0))

    def test_03_local_stop_latched(self):
        ctrl = self.control()
        self.assertTrue(ctrl.allow(0))
        (ctrl.folder / "STOP").touch()
        self.assertFalse(ctrl.allow(1))
        self.assertEqual(ctrl.stopped, "local_stop")

    def test_04_time_poll_failure(self):
        ctrl = self.control()
        ctrl.clock = lambda: 100
        ctrl.reader = lambda: lease(now=100)
        self.assertTrue(ctrl.allow(0))
        ctrl.reader = lambda: (_ for _ in ()).throw(TimeoutError("sensitive_detail"))
        ctrl.clock = lambda: 130
        self.assertFalse(ctrl.allow(1))
        self.assertNotIn("sensitive_detail", self.stdout.getvalue())

    def test_05_patience_never_stops(self):
        result = fixed_updates(
            self.control(),
            40,
            lambda step: True,
            lambda step: 0.8,
            lambda _: None,
            dict(self.policy["patience"], check_every=2, warmup=2),
        )
        self.assertEqual((result["steps"], result["convergence"]), (40, "plateau_observed"))

    def test_06_unconverged_budget(self):
        result = fixed_updates(
            self.control(),
            47,
            lambda step: True,
            lambda step: 1 / step,
            lambda _: None,
            dict(self.policy["patience"], check_every=2, warmup=2),
        )
        self.assertEqual(
            (result["steps"], result["best_step"], result["convergence"]), (47, 47, "no_plateau_at_N")
        )

    def test_07_release_gate(self):
        for stage in ("cpu_stop", "timing", "pilot", "main"):
            with self.assertRaises(PermissionError):
                require_authorized(self.policy, "test", stage, kaggle=True)
        self.policy["approval"].update(kaggle_gpu=True, kaggle_stop_proven=True)
        self.policy["audit_complete"] = ["test"]
        with self.assertRaises(PermissionError):
            require_authorized(
                self.policy, "test", "timing", kaggle=True, verified_stop={"origin": "oracle_loopback"}
            )
        with self.assertRaises(PermissionError):
            require_authorized(self.policy, "test", "main", kaggle=False)

    def test_08_fixed_updates_and_rates(self):
        with self.assertRaises(ValueError):
            budget(self.policy, "test")
        self.policy["calibration"].update(fixed_update_count=3000, fixed_batch_by_model={"test": 4})
        self.assertEqual(budget(self.policy, "test", True), (300, 4))
        self.assertEqual(budget(self.policy, "test"), (3000, 4))
        grid = [1e-4, 2e-4, 4e-4]
        scores = {key: dict(zip(grid, [0.3, 0.2, 0.4])) for key in ("E03", "E07", "E10")}
        self.assertEqual(select_rate(scores, grid), grid[1])
        scores["E08"] = scores.pop("E07")
        with self.assertRaises(ValueError):
            select_rate(scores, grid)

    def test_09_skip_update_fails(self):
        with self.assertRaises(RuntimeError):
            fixed_updates(self.control(), 10, lambda step: False, None, None, self.policy["patience"])

    def test_10_setup_failure_no_allocation(self):
        plan = dict(stage="cpu_stop", run_id="local-only", model="synthetic_counter")
        result = guarded_run(
            self.temp, self.policy, plan, "commit", lambda: ("http://host", "unused"), None, kaggle=False
        )
        self.assertEqual((result["steps"], result["reason"]), (0, "flag_setup_ValueError"))
        self.assertTrue((self.temp / "identity.json").is_file())


if __name__ == "__main__":
    unittest.main()
