import copy, json, threading, time, unittest, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import resume28 as r
from extend21 import handler

PLAN = r.rd(r.F / "run.json")["config"]["plan"]


class T(unittest.TestCase):
    def setUp(self):
        self.q = r.rd(r.LEDGER)

    def hold(self, model, reason):
        self.q["model_hold"][model] = dict(id="x", reason=reason, at="")

    def test_now(self):
        self.assertTrue(r.permitted(PLAN, self.q))

    def test_passing_hold_is_ignored_and_ledger_untouched(self):
        for reason in r.PASSING:
            self.hold("transolver", reason)
            before = copy.deepcopy(self.q)
            self.assertTrue(r.permitted(PLAN, self.q))
            self.assertEqual(before, self.q)

    def test_real_failure_stops(self):
        self.hold("lite-5M", "nonfinite")
        with self.assertRaises(AssertionError):
            r.permitted(PLAN, self.q)

    def test_moved_to_laptop_stops(self):
        self.q["jobs"]["r16-p2_phone-transolver-09-s41"].update(owner="pc", stage="reserved")
        with self.assertRaises((AssertionError, KeyError)):
            r.permitted(PLAN, self.q)

    def test_grace(self):
        t, ok = [0.0], [True]

        def check():
            assert ok[0]

        p = r.Permission(check, lambda: t[0])
        self.assertFalse(p.valid())
        p.refresh(); ok[0] = False
        t[0] = 60; p.refresh(); self.assertTrue(p.valid())
        t[0] = 95; p.refresh(); self.assertFalse(p.valid())
        ok[0] = True; p.refresh(); self.assertTrue(p.valid())

    def test_blocked_status_loop_keeps_permission(self):
        t = time.monotonic; p = r.Permission(lambda: None); p.keep(.05); time.sleep(.2)
        a = p.good; time.sleep(.2); self.assertGreater(p.good, a)

    def test_http(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "a" / "b" / "c"; f.mkdir(parents=True)
            t = [0.0]; p = r.Permission(lambda: None, lambda: t[0]); p.refresh()
            base = handler(f, "run", "tok", "test", time.monotonic() + 60)
            with ThreadingHTTPServer(("127.0.0.1", 0), r.fenced(base, p, f, "tok")) as s:
                threading.Thread(target=s.serve_forever, daemon=True).start()

                def get():
                    q = urllib.request.Request(f"http://127.0.0.1:{s.server_port}/", headers={"Authorization": "Bearer tok"})
                    return json.load(urllib.request.urlopen(q, timeout=3))["state"]

                self.assertEqual(get(), "RUN"); self.assertFalse((f / "STOP").exists())
                t[0] = 200; self.assertEqual(get(), "STOP"); self.assertTrue((f / "STOP").exists())
                s.shutdown()


if __name__ == "__main__":
    unittest.main()
