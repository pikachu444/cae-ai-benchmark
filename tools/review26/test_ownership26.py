import unittest
from ownership26 import E09, K, V, sha, CHECK, PLAN0, preconditions, rd


class Transfer(unittest.TestCase):
    def setUp(self):
        # Use the signed ledger before review29 renamed the E08 reservations.
        archive = V / "out/review29/continuation"
        before = archive / "previous.json"
        self.assertEqual(sha(before), rd(archive / "contract.json")["previous"])
        self.q = rd(before)
        for k in E09:
            self.q["jobs"][k] = dict(
                spec=self.q["jobs"][k]["spec"], stage="reserved", owner="k1-stop"
            )
        self.source = (K / "private/probe.py").read_text()
        self.record = rd(CHECK)

    def verify(self):
        return preconditions(self.q, self.record, PLAN0["slots"], self.source)

    def test_same_fence(self):
        self.assertTrue(self.verify())

    def test_one_worker_bypass(self):
        self.source = self.source.replace("for i in range(2):", "for i in range(1):")
        self.assertRaises(AssertionError, self.verify)

    def test_unknown_gate(self):
        self.source = self.source.replace("control_unavailable_", "skip")
        self.assertRaises(AssertionError, self.verify)

    def test_old_manifest(self):
        self.record["jobs"].pop()
        self.assertRaises(AssertionError, self.verify)

    def test_no_duplicate(self):
        self.q["jobs"][E09[0]]["owner"] = "pc"
        self.assertRaises(AssertionError, self.verify)
