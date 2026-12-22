from copy import deepcopy
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import ledger26 as ledger
from lane25 import rd
from policy26 import next_failure
from routing26 import anomaly, held, next_work, validate


class Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = {s["id"]: s for s in ledger.inventory()[0]}

    def setUp(self):
        # Each scenario starts from the frozen roster, independent of current K2 transfers.
        self.q = dict(
            jobs={
                k: dict(owner="pc", stage="reserved", spec=deepcopy(s))
                for k, s in self.expected.items()
            }
        )
        self.jobs = validate(self.q, self.expected)
        for k, r in self.jobs.items():
            if r["spec"]["ex"] == "E08":
                r.update(
                    stage="verified", score=dict(case_pct=11.0, matched_mean=20.88)
                )
            elif r["owner"] == "pc":
                r.pop("score", None)
                r.update(stage="reserved")
        self.q["continuous26"] = dict(
            failure=next_failure({}, None), wave=None, completed=[], slots=1
        )
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        for name, new in [
            ("WAVES", self.folder / "waves"),
            ("CLAIMS", self.folder / "claims"),
            ("PLAN", self.folder / "roster.json"),
            ("O", self.folder / "output"),
            ("OUT", self.folder / "v25"),
            ("LEDGER", self.folder / "ledger.json"),
        ]:
            mock = patch.object(ledger, name, new)
            mock.start()
            self.addCleanup(mock.stop)
        for p in (ledger.CLAIMS, ledger.OUT, ledger.WAVES, ledger.O):
            p.mkdir()
        ledger.dump(ledger.PLAN, self.expected)
        ledger.dump(
            ledger.OUT / "summary.json",
            {"probes": {"geotransolver": {"peak": 1410424832}}},
        )
        ledger.dump(ledger.LEDGER, self.q)

        @contextmanager
        def lock():
            q = rd(ledger.LEDGER)
            yield q
            ledger.dump(ledger.LEDGER, q)

        for name, fn in [("locked", lock), ("safe", lambda: True)]:
            mock = patch.object(ledger, name, fn)
            mock.start()
            self.addCleanup(mock.stop)

    def test_claim_roundtrip_no_duplicate(self):
        which = ledger.claim()
        first = ledger.check_wave(which)
        self.assertEqual(which, ledger.claim())
        self.assertEqual(len(ledger.files(first)), 1)
        key = next(iter(first["claims"]))
        self.assertIn("E07", key)
        self.assertEqual(first["mode"], "measure")
        profile = dict(
            step=200, s_step=0.14, peak=1000000000, reserved=500000000, paused=0
        )
        ledger.close_wave(which, {}, {key: dict(stage="profiled", profile=profile)})
        another = ledger.claim()
        second = ledger.check_wave(another)
        self.assertEqual(second["mode"], "continue")
        self.assertEqual(
            first["claims"][key]["session"], second["claims"][key]["session"]
        )
        self.assertEqual(
            first["claims"][key]["run_id"], second["claims"][key]["run_id"]
        )
        self.assertNotEqual(which, another)

    def test_failure_quarantine(self):
        for i in range(2):
            digest = ledger.claim()
            k = next(iter(ledger.check_wave(digest)["claims"]))
            lane = ledger.close_wave(
                digest, {}, {k: dict(stage="quarantined", reason="io_line")}
            )
            self.assertEqual(lane["failure"]["block"], bool(i))
        self.assertRaises(AssertionError, ledger.claim)

    def test_held_attribution(self):
        token = ledger.claim()
        k = next(iter(ledger.check_wave(token)["claims"]))
        model = self.jobs[k]["spec"]["model"]
        ledger.close_wave(
            token,
            {},
            {k: dict(stage="verified", score={"case_pct": 56, "matched_mean": 52})},
        )
        q = rd(ledger.LEDGER)
        self.assertEqual(q["jobs"][k]["stage"], "investigate")
        self.assertIn(model, q["model_hold"])
        self.assertNotIn(model, next(iter(ledger.check_wave(ledger.claim())["claims"])))

    def test_only_authorized_secondary(self):
        k = next(k for k, r in self.jobs.items() if r["spec"]["ex"] == "09")
        self.jobs[k].update(owner="k2", stage="reserved_k2")
        self.assertRaises(AssertionError, validate, self.q, self.expected)
        self.q["secondary28"] = dict(ids=[k], reservation="approved")
        self.assertEqual(validate(self.q, self.expected)[k]["owner"], "k2")

    def test_multiple_secondary_ids(self):
        keys = [k for k, r in self.jobs.items() if r["spec"]["ex"] == "09"][:3]
        self.assertEqual(len(keys), 3)
        for k in keys:
            self.jobs[k].update(owner="k2", stage="queued")
        self.q["secondary28"] = dict(ids=keys, reservation="approved")
        self.assertEqual(
            sum(r["owner"] == "k2" for r in validate(self.q, self.expected).values()), 3
        )
        self.q["secondary28"]["ids"] = keys[1:]
        self.assertRaises(AssertionError, validate, self.q, self.expected)

    def test_geo_hold(self):
        self.q["geo27"] = {"stage": "pending_rule"}
        self.assertIn("geotransolver", held(self.q, self.jobs, 20.883))
        self.q["geo27"] = {"stage": "retained"}
        self.assertNotIn("geotransolver", held(self.q, self.jobs, 20.883))

    def test_suspected_back(self):
        self.q["audit27_suspects"] = ["transolver", "meshgraphnet"]
        _, keys = next_work(self.q, self.jobs, set(), 1)
        self.assertNotIn(
            self.jobs[keys[0]]["spec"]["model"], self.q["audit27_suspects"]
        )

    def test_tamper(self):
        d = ledger.claim()
        w = ledger.check_wave(d)
        ledger.files(w)[0].write_bytes(b"tampered")
        self.assertRaises(AssertionError, ledger.files, w)

    def test_different_track(self):
        k = next(
            k
            for k, v in self.jobs.items()
            if v["spec"]["ex"] == "E7" or v["spec"]["ex"] == "E8"
        )
        self.assertIsNone(anomaly(self.jobs, k, {"case_pct": 60, "matched_mean": 70}))
        self.assertEqual(
            anomaly(self.jobs, k, {"case_pct": float("nan"), "matched_mean": 70}),
            "nonfinite",
        )

    def test_checkpoint_not_moved(self):
        d = ledger.claim()
        k = next(iter(ledger.check_wave(d)["claims"]))
        with ledger.locked() as q:
            q["jobs"][k]["session"] = "other"
        self.assertRaises(AssertionError, ledger.check_wave, d)
