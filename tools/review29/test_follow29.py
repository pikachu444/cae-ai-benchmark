from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import contextlib
import follow29 as f


class Handoff(TestCase):
    def test_paired_enumeration(self):
        bundle = f.validate()
        keys = [f.key(m, e, s, a) for m in f.MODELS for e, s in f.PAIRS for a in f.ARMS]
        self.assertEqual(len(set(keys)), 48)
        self.assertEqual(set(keys), set(bundle["entries"]))
        for k in keys:
            self.assertEqual(f.rd(f.GPU / k / "manifest.json")["pc_owner"], k)

    def test_reject_does_not_change_order(self):
        with patch.object(f, "locked", side_effect=RuntimeError):
            self.assertFalse(f.protect({"decision": "retain"}))

    def test_hold_after_final_control(self):
        q = {
            "jobs": {f.AR: {"stage": "after_geo27", "owner": "pc"}},
            "geo27": {"stage": "blocked"},
        }
        with (
            TemporaryDirectory() as folder,
            patch.object(f, "locked", return_value=contextlib.nullcontext(q)),
            patch.object(f, "O", Path(folder)),
            patch.object(f, "HANDOFF", Path(folder) / "handoff"),
        ):
            self.assertTrue(f.protect({"decision": "adopt"}))
            self.assertEqual(q["jobs"][f.AR]["stage"], "wait_global29")
            self.assertEqual(len(q["scale29"]["dynamic_only"]), 7)
            self.assertNotIn("model_hold", q)

    def test_no_claim_over_training(self):
        q = {"jobs": {f.AR: {"stage": "training", "owner": "pc"}}}
        with patch.object(f, "locked", return_value=contextlib.nullcontext(q)):
            with self.assertRaises(AssertionError):
                f.protect({"decision": "adopt"})

    def test_no_verdict_at_five(self):
        with self.assertRaises(AssertionError):
            f.matched(f.rows(f.P / "validation.csv")[:5])
