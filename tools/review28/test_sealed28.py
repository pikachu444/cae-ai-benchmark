import hashlib
import unittest
from impact28 import choose, engine, reference, helper, WORKER
from sealcheck28 import signature


class Sealed(unittest.TestCase):
    def test_unseen(self):
        jobs = choose()
        self.assertEqual(len(jobs), 40)
        self.assertFalse(set(x["key"] for x, _ in jobs) & reference()[0])
        for ex in ["01", "02"]:
            self.assertEqual(sum(x["case"] == ex for x, _ in jobs), 20)

    def test_cards(self):
        for ref in reference()[1]["jobs"]:
            card = engine(ref["key"])
            self.assertEqual(hashlib.sha256(card).hexdigest(), ref["rad"])
            self.assertEqual(card.count(b"/TMAX"), 2)
            self.assertIn(b"/TFILE/4\n0\n", card)
        with self.assertRaises(AssertionError):
            engine("../09")

    def test_solver_only(self):
        raw = WORKER.read_bytes()
        compile(raw, str(WORKER), "exec")
        for name in [
            b"def review",
            b"read_history",
            b"th_to_csv",
            b"numpy",
            b"torch",
            b"qc.",
        ]:
            self.assertNotIn(name, raw + helper())
        self.assertIn(b'open("x")', raw)

    def test_digests(self):
        self.assertEqual(signature(dict(x=2, y=3)), signature(dict(y=3, x=2)))
        self.assertNotEqual(signature(dict(score=False)), signature(dict(score=True)))
