"""Offline tests only. No SSH, submission, change of ownership or training."""

from unittest import TestCase, main
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import inspect, json, time, threading, subprocess, secrets
import operator16, operator21, plan16, queue21, extend21, node21, reclaim21
from owners21 import (
    APP,
    ALL,
    PLAN,
    MAP,
    O,
    FIXED,
    claim,
    next_pc,
    refresh,
    remaining,
    MODELS,
)
from context import rd, sha, V


class Windows(TestCase):
    def test_entry(self):
        for m in MODELS:
            peak = rd(APP)["peak"][m]
            self.assertFalse(node21.admits(peak + 499999999, peak))
            self.assertTrue(node21.admits(peak + 500000000, peak))

    def test_pause(self):
        from worker20 import Meter, RULE

        self.assertEqual(RULE["low_water_bytes"], 512 * 2**20)
        self.assertEqual(RULE["resume_bytes"], 768 * 2**20)
        self.assertIn("free < 768 * MIB", inspect.getsource(node21.supervisor))
        p = Meter.__new__(Meter)
        p.low = False
        p.minimum = 2**40
        with patch("psutil.virtual_memory") as m:
            for threshold, val in ((512, False), (511, True), (768, True)):
                m.return_value.available = threshold * 2**20
                p.sample()
                self.assertEqual(p.low, val)

    def test_approved(self):
        app = rd(APP)
        self.assertEqual(sha(APP), rd(O / "release.json")["manifest"])
        self.assertEqual(app["commit"], FIXED)
        self.assertEqual(len(app["jobs"]), 26)
        self.assertEqual(app["files"]["node21.py"], sha(Path(node21.__file__)))
        self.assertEqual(app["files"]["kaggle.zip"], plan16.bundle()[0])
        subprocess.run(
            ["git", "diff", "--exit-code", FIXED, "--", "src", "tools/review16"],
            cwd=V,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for k, s in app["jobs"].items():
            self.assertEqual(ALL[k], s)
            self.assertEqual((s["updates"], s["seed"], s["batch"]), (8000, 41, 1))

    def test_disjoint(self):
        for k, m in rd(APP)["examples"].items():
            self.assertFalse(set(m["train"]) & set(m["val"]))
            self.assertEqual(
                {k + ".pt", *(x + ".pt" for x in m["train"] + m["val"])},
                set(m["files"]),
            )

    def test_reclaim_scope(self):
        args = [
            "python",
            "-X",
            "utf8",
            "-Bu",
            str(reclaim21.ROOT / "node21.py"),
            "worker",
            "manifest",
            "key",
            "1",
        ]
        self.assertTrue(reclaim21.matches(args, "manifest", "key"))
        for i in (1, 4, 5, 6, 7, 8):
            other = args.copy()
            other[i] = "unrelated"
            self.assertFalse(reclaim21.matches(other, "manifest", "key"))
        self.assertFalse(reclaim21.eligible(511 * 2**20, 600 * 2**20, 3))
        self.assertFalse(reclaim21.eligible(850 * 2**20, 500 * 2**20, 1))

    def test_stop(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(node21, "ROOT", root),
                patch.object(node21, "BASE", root / "base"),
            ):
                work = root / "job"
                work.mkdir()
                self.assertFalse(node21.stopped(work))
                (work / "STOP").touch()
                self.assertTrue(node21.stopped(work))


class Assign(TestCase):
    def setUp(self):
        self.q = {"claims": {}}
        refresh(self.q)
        self.first = next_pc(self.q)
        self.n = MAP[self.first["id"]]

    def test_serial(self):
        self.assertEqual(self.first["ex"], "E01")
        claim(self.q, [self.first], "pc", "s")
        with self.assertRaises(AssertionError):
            claim(self.q, [next_pc(self.q)], "pc", "s2")

    def test_windows_first(self):
        before = remaining(self.n, self.q)
        claim(self.q, [self.first], "pc", "s")
        self.assertNotIn(self.first, remaining(self.n, self.q))
        with self.assertRaises(AssertionError):
            claim(self.q, before, "kaggle", self.n)
        claim(self.q, remaining(self.n, self.q), "kaggle", self.n)
        self.assertEqual(self.q["claims"][self.first["id"]]["owner"], "pc")

    def test_kaggle_first(self):
        claim(self.q, remaining(self.n, self.q), "kaggle", self.n)
        self.assertNotEqual(next_pc(self.q), self.first)
        with self.assertRaises(AssertionError):
            claim(self.q, [self.first], "pc", "s")

    def test_serial_complete(self):
        for m in MODELS:
            for i in range(13):
                s = next_pc(self.q)
                self.assertEqual(s["model"], m)
                claim(self.q, [s], "pc", str(i))
                if i == 12:
                    self.assertIsNone(next_pc(self.q))
                self.q["claims"][s["id"]]["verified"] = True
        self.assertIsNone(next_pc(self.q))
        for n in rd(PLAN):
            claim(self.q, remaining(n, self.q), "kaggle", n)
        self.assertEqual(set(self.q["claims"]), set(ALL))

    def test_no_foreign(self):
        with self.assertRaises(ValueError):
            claim(self.q, [], "pc", "s")
        with self.assertRaises(ValueError):
            claim(self.q, [self.first] * 2, "pc", "s")
        with self.assertRaises(AssertionError):
            claim(self.q, [dict(self.first, seed=2)], "pc", "s")

    def test_bounds(self):
        names = set()
        for n, (group, jobs) in rd(PLAN).items():
            name = queue21.public_name(n)
            self.assertNotIn(name, rd(PLAN))
            names.add(name)
            for drop in ((), MODELS[:1], MODELS):
                sample = [s for s in jobs if s["model"] not in drop]
                with patch.object(plan16, "tasks", return_value=(group, sample)):
                    self.assertEqual(queue21.need(n, sample), plan16.bound(name))
                    self.assertTrue(all(plan16.layout(name)["slots"]))
        self.assertEqual(len(names), 16)

    def test_full_handoff(self):
        # Run all 16 launches in memory, without invoking the submitter.
        with TemporaryDirectory() as tmp:
            from context import dump

            dst = Path(tmp)
            with (
                patch.object(queue21, "guard"),
                patch.object(queue21, "O", dst),
                patch.object(queue21, "DIR", dst),
                patch.object(queue21, "K", dst),
                patch.object(queue21, "L", dst / "ledger.json"),
                patch.object(plan16, "tasks", queue21.tasks),
                patch.object(plan16, "layout", queue21.layout),
            ):
                dump(dst / "verified.json", {})
                dump(dst / "handoff.json", dict(verified=sha(dst / "verified.json")))
                dump(dst / "tests.json", {})
                claim(self.q, [self.first], "pc", "s")
                for n in rd(PLAN):
                    jobs = remaining(n, self.q)
                    claim(self.q, jobs, "kaggle", n)
                    dump(
                        queue21.receipt(n), dict(name=n, original=sha(PLAN), jobs=jobs)
                    )
                    dump(queue21.L, self.q)
                    name = queue21.public_name(n)
                    plan = plan16.layout(name)
                    self.assertEqual(queue21.need(n, jobs), plan16.bound(name))
                    self.assertEqual(
                        sorted(x["id"] for x in sum(plan["slots"], [])),
                        sorted(x["id"] for x in jobs),
                    )
                    for s in jobs:
                        self.q["claims"][s["id"]]["verified"] = True

    def test_deadlines_only(self):
        expected = (
            inspect.getsource(operator16.submit)
            .replace("seconds + 920", "seconds + 920 + EXTRA")
            .replace("seconds + 860", "seconds + 860 + EXTRA")
        )
        self.assertEqual(expected, inspect.getsource(operator21.submit))
        self.assertEqual(operator21.EXTRA, 12 * 3600)


class LiveControl(TestCase):
    def test_expiry(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(extend21.state(Path(tmp), time.monotonic() - 1), "STOP")

    def test_signal(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            key = secrets.token_hex(12)
            handler = extend21.handler(
                p, "local", key, secrets.token_hex(12), time.monotonic() + 10
            )
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                th = threading.Thread(target=server.serve_forever, daemon=True)
                th.start()
                try:
                    url = "http://127.0.0.1:%d/" % server.server_port
                    with self.assertRaises(HTTPError) as e:
                        urlopen(url, timeout=3)
                    self.assertEqual(e.exception.code, 404)
                    for state in ("RUN", "STOP"):
                        if state == "STOP":
                            (p / "STOP").touch()
                        req = Request(
                            url,
                            headers={
                                "Authorization": "Bearer " + key,
                                "X-CAE-Progress": "0/0/40,1/0/30",
                            },
                        )
                        with urlopen(req, timeout=3) as response:
                            r = json.load(response)
                        self.assertEqual((r["run_id"], r["state"]), ("local", state))
                    self.assertEqual(
                        json.loads((p / "reads.jsonl").read_text().splitlines()[0])[
                            "progress"
                        ],
                        [[0, 0, 40], [1, 0, 30]],
                    )
                finally:
                    server.shutdown()
                    th.join()


if __name__ == "__main__":
    main()
