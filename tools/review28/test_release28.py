import tempfile
from pathlib import Path
import unittest
from release28 import after_pair, verify, dump, sha, HEADER, CHECK


class Holdout(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.a = Path(d.name) / "old"
        self.b = Path(d.name) / "new"

    def test_no_early_launch(self):
        for decision in ("adopt", "retain"):
            self.assertIsNone(after_pair(decision, self.a, self.b))
        with self.assertRaises(ValueError):
            after_pair("pending", self.a, self.b)

    def test_requires_evidence(self):
        p = self.b / "eligibility"
        p.mkdir(parents=True)
        original = self.b / "single.json"
        dump(original, dict(reason=["sample"], slots=1))
        dump(
            p / "verified.json",
            dict(pair_run=False, allowed_slots=1, proof=sha(original)),
        )
        self.assertEqual(after_pair("adopt", self.a, self.b), p / "verified.json")
        self.assertIsNone(after_pair("retain", self.a, self.b))
        dump(original, dict(reason=["other"]))
        with self.assertRaises(AssertionError):
            after_pair("adopt", self.a, self.b)

    def test_no_launch_from_validation(self):
        compile(HEADER + CHECK, "read_only", "exec")
        self.assertNotIn("--start", CHECK)
        self.assertIn("--check", CHECK)
        self.assertEqual(verify()["inputs"], 40)
