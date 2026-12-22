import unittest
import test_k2
from assign28 import reserve, NAME
from recall29 import stopped, release


class Reclaim(unittest.TestCase):
    def test_no_transfer_during_start(self):
        local = {"state": "STOP", "issued_unix": 8}
        for s, h in [
            ("running", [local]),
            ("queued", [dict(state="RUN"), local]),
            ("queued", []),
        ]:
            with self.assertRaises(AssertionError):
                stopped(s, h, local, 10)
        self.assertTrue(stopped("queued", [local], local, 10))

    def test_hold_only_changed_rows(self):
        base = test_k2.Fence()
        base.setUp()
        q = base.q
        base.plan["data"] = dict(manifest="old")
        key = reserve(q, base.specs, base.plan)
        change = dict(
            wave=NAME,
            reservation=key,
            released_code="code",
            reason="change",
            affected=[base.ids[0]],
            track="p1_dynamic",
            old_manifest="old",
        )
        with self.assertRaises(AssertionError):
            release(q, base.plan, change)
        change["track"] = "p2_phone"
        actions = release(q, base.plan, change)
        self.assertEqual(len(actions), 3)
        self.assertEqual(actions[base.ids[0]]["stage"], "diagnose")
        self.assertEqual(actions[base.ids[1]]["stage"], "reserved")
        self.assertTrue(all(q["jobs"][k]["owner"] == "pc" for k in actions))
