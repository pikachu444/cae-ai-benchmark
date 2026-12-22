import copy
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import urllib.request
from http.server import ThreadingHTTPServer
import unittest
from unittest.mock import patch

from assign28 import (
    rd,
    ROSTER,
    LEDGER,
    eligible,
    capacity,
    reserve,
    authorize,
    MODELS,
    NAME,
)
from lease28 import fenced
from extend21 import handler


class Fence(unittest.TestCase):
    def setUp(self):
        self.specs = rd(ROSTER)
        self.q = rd(LEDGER)
        self.q.pop("secondary28", None)
        self.q["model_hold"] = {}
        for k, row in list(self.q["jobs"].items()):
            spec = row["spec"]
            if spec["role"] != "main":
                continue
            val = dict(owner="pc", stage="reserved", spec=spec)
            if spec["ex"] == "E08" and spec["model"] in MODELS:
                val.update(stage="verified", score=dict(case_pct=10, matched_mean=20))
            self.q["jobs"][k] = val
        tasks = eligible(self.q, self.specs)
        self.plan = dict(run_id="single", slots=[tasks[:1], tasks[1:]])
        self.ids = [s["id"] for s in tasks]

    def test_single(self):
        reserve(self.q, self.specs, self.plan)
        self.assertTrue(authorize(self.q, self.specs, self.plan))
        with self.assertRaises(AssertionError):
            reserve(self.q, self.specs, self.plan)

    def test_duplicate(self):
        self.plan["slots"][0].append(self.plan["slots"][1][0])
        with self.assertRaises(AssertionError):
            reserve(self.q, self.specs, self.plan)

    def test_active_pc(self):
        self.q["jobs"][self.ids[0]]["stage"] = "training"
        with self.assertRaises(AssertionError):
            reserve(self.q, self.specs, self.plan)

    def test_recheck(self):
        reserve(self.q, self.specs, self.plan)
        for change in [
            dict(owner="pc"),
            dict(score={"case_pct": 1}),
            dict(session="other"),
            dict(k2_session="other"),
        ]:
            q = copy.deepcopy(self.q)
            q["jobs"][self.ids[-1]].update(change)
            with self.assertRaises(AssertionError):
                authorize(q, self.specs, self.plan)

    def test_suspect(self):
        self.q["audit27_suspects"].append("transolver")
        with self.assertRaises(AssertionError):
            reserve(self.q, self.specs, self.plan)

    def test_lock_after_start(self):
        reserve(self.q, self.specs, self.plan)
        self.q["model_hold"]["lite-29M"] = "bad result"
        with self.assertRaises(AssertionError):
            authorize(self.q, self.specs, self.plan)

    def test_capacity(self):
        from assign28 import K

        budget = dict(allowed_s=108000, used_s=70069.42, reserved_s=0)
        caps = {K.name: 8462}
        self.assertEqual(capacity(budget, caps, 25868), 0)
        for slots, t in ((caps, 25869), ({**caps, NAME: 500}, 3600)):
            with self.assertRaises(ValueError):
                capacity(budget, slots, t)

    def test_private_stop(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            base = handler(folder, "trial", "local-test", "dummy", time.monotonic() + 5)
            with ThreadingHTTPServer(
                ("127.0.0.1", 0), fenced(base, folder, {}, "local-test")
            ) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    req = urllib.request.Request(
                        "http://127.0.0.1:%d/" % server.server_port,
                        headers={"Authorization": "Bearer local-test"},
                    )
                    for permit, expected in (
                        (True, "RUN"),
                        (False, "STOP"),
                        (True, "STOP"),
                    ):
                        with (
                            patch("lease28.allowed", return_value=permit),
                            urllib.request.urlopen(req, timeout=2) as reply,
                        ):
                            self.assertEqual(json.load(reply)["state"], expected)
                finally:
                    server.shutdown()
                    thread.join()


class JobStart(unittest.TestCase):
    def test_earlier_grant_does_not_start_next_job(self):
        from start28 import fresh

        grants = iter([{"issued_unix": 3}, {"issued_unix": 5}])
        self.assertEqual(fresh(lambda: next(grants), 4)["issued_unix"], 5)

    def test_unavailable_stops(self):
        from start28 import fresh

        def refuse():
            raise InterruptedError("STOP")

        with self.assertRaises(InterruptedError):
            fresh(refuse, 4)
