"""No real invocation of the Windows or Kaggle launchers in any test."""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import transition30 as t
from context import dump, sha
from selection29 import revision, GEO, MODELS
from test_selection29 import example


class Handoff(unittest.TestCase):
    def test_decision_space(self):
        result = t.audit()
        self.assertEqual((result["cases"], result["roles"]), (64, 102))

    def test_legacy_does_not_own_ar(self):
        q, ids = example()
        k = "meshgraphnet_ar-E08"
        decisions = dict.fromkeys(MODELS, "retain")
        decisions[GEO] = "adopt"
        for change in (
            dict(stage="after_geo27"),
            dict(session="stale"),
            dict(owner="k2"),
        ):
            book, _ = example()
            book["jobs"][k].update(change)
            with self.assertRaises(AssertionError):
                revision(book, ids, decisions)
        q1, _ = revision(q, ids, decisions)
        self.assertEqual(q1["jobs"][k]["stage"], "fit")
        self.assertEqual(q["jobs"][k]["stage"], "wait_global29")

    def test_unique_gate(self):
        self.assertEqual(t.branch(None, True, set()), "pair")
        self.assertEqual(t.branch(None, False, set()), "pending")
        single = dict(slots=1, reason=["meshgraphnet"])
        self.assertEqual(t.branch(single, False, {"meshgraphnet"}), "solo")
        for paired, reasons in (
            (True, {"meshgraphnet"}),
            (False, set()),
            (False, {"transolver"}),
        ):
            with self.assertRaises(ValueError):
                t.branch(single, paired, reasons)

    def test_no_fake_pair_after_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            dump(p / "single.json", dict(slots=1, reason=["meshgraphnet"]))
            with (
                patch.object(t.r, "ROOT", p),
                patch.object(t.r, "PAIR", p / "pair"),
                patch.object(t.r.ledger, "PAIR", p / "pair"),
            ):
                self.assertEqual(t.r.pair_slots(), 1)
                proof = t.after_pair("adopt", p / "old", p)
                self.assertEqual(proof, p / "eligibility/verified.json")
                self.assertFalse((p / "pair").exists())
                self.assertEqual(t.r.pair_slots(), 1)

    def test_seal_mandatory(self):
        with tempfile.TemporaryDirectory() as tmp:
            gate = Path(tmp) / "entry"
            gate.write_text("receipt")
            mark = Path(tmp) / "mark"
            meta = {"after_pair": sha(gate)}
            dump(mark, meta)
            out = dict(scored=0, release=sha(mark), finished=list(range(40)))
            with patch.object(t, "MARK", mark):
                t.receipt(meta, gate, out)
                for change in [
                    dict(release="wrong"),
                    dict(finished=[2]),
                    dict(scored=1),
                ]:
                    with self.assertRaises(AssertionError):
                        t.receipt(meta, gate, dict(out, **change))

    def test_no_takeover_of_normal_queue(self):
        with (
            patch.object(t, "disposition", return_value="pair"),
            patch.object(t.r.ledger, "claim") as submit,
        ):
            with self.assertRaises(AssertionError):
                t.remaining()
            submit.assert_not_called()
