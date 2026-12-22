"""A fully offline rehearsal uses the signed local inventory in a disposable private directory."""

import unittest
from unittest.mock import patch
from pathlib import Path
import sys
import subprocess
import tempfile
import resume29 as bridge
from context import rd, sha, dump
from selection29 import revision, profiles
from adapters29 import source
from method29 import active


def simulate(blocked):
    """Use an isolated interpreter. Never send, submit, acquire machine locks or modify the live book."""
    r = bridge
    old = r.single.LEDGER
    digest = sha(old)
    book = rd(old)
    if book.get("prior29"):
        book = rd(r.ROOT / "previous.json")
    book["scale29"] = {"stage": "contrast"}
    key = r.single.JOBS["meshgraphnet_ar"]["id"]
    book["jobs"][key] = dict(
        owner="pc", stage="wait_global29", spec=book["jobs"][key]["spec"]
    )
    q, roster = revision(book, rd(r.ROSTER), dict.fromkeys(r.ORDER, "adopt"))
    app = r.link(q, roster, rd(r.single.OUT / "summary.json"), profiles())
    with tempfile.TemporaryDirectory(dir=r.D) as location:
        root = Path(location)
        r.ROOT = root
        r.PAIR = root / "pair"
        r.PLAN = root / "roster.json"
        r.SIGN = root / "contract.json"
        r.APP = root / "application.json"
        r.single.LEDGER = r.twin.LEDGER = r.ledger.LEDGER = r.sequence.LEDGER = (
            root / "owners.json"
        )
        assert r.single.LEDGER != old and r.single.LEDGER.parent == root
        for name in ("e09-handoff.json", "installed.json"):
            (root / name).write_bytes((r.OLD / name).read_bytes())
        for n, text in source().items():
            (root / n).write_text(text)
        dump(r.PLAN, roster)
        (root / "station26.py").write_bytes((root / "station29.py").read_bytes())
        app["selection29"]["code"] = "dry"
        dump(r.APP, app)
        dump(
            r.SIGN,
            dict(
                application=sha(r.APP),
                roster=sha(r.PLAN),
                assets={"station29.py": sha(root / "station29.py")},
                approved=sha(r.ROSTER),
            ),
        )
        q["scale29"]["contract"] = sha(r.SIGN)
        dump(r.single.LEDGER, q)
        r.configure()
        r.ledger.confirm = lambda: None
        r.single.send = lambda paths: None
        r.forbid = lambda: None
        r.single.O = r.ledger.O = root / "private"
        r.single.O.mkdir()
        r.single.OUT = root / "scratch"
        r.single.OUT.mkdir()
        (r.single.OUT / "setup.json").write_bytes(
            (r.ledger.OUT / "setup.json").read_bytes()
        )
        r.ledger.arm()
        for model, spec in r.twin.JOBS.items():
            k = spec["id"]
            j = q["jobs"][k]
            assert j["stage"] == "fit"
            path = root / k
            path.mkdir()
            auth = r.single.manifest(path, k, spec, "offline", j["cost"]["peak"])
            assert auth == sha(path / "manifest.json")
            p = rd(path / "manifest.json")
            assert active(spec, p["selection29"], p["examples"]["E08"])
            j.update(stage="verified", score=dict(case_pct=12))
        assert len(r.pair_specs(q)) == 2
        if blocked:
            q["model_hold"] = {"meshgraphnet": {"reason": "test"}}
            dump(root / "single.json", dict(slots=1, reason=["meshgraphnet"]))
        else:
            proofs = {}
            for k in r.pair_policy25.IDS:
                p = r.single.O / k
                p.mkdir()
                dump(p / "verified.json", dict(simulation=True))
                proofs[k] = sha(p / "verified.json")
                q["jobs"][k].update(
                    stage="verified", score=dict(case_pct=10, verified=proofs[k])
                )
            r.PAIR.mkdir()
            decision = dict(valid=False, slots=1)
            dump(r.PAIR / "verified.json", dict(decision=decision, verified=proofs))
            dump(
                r.PAIR / "status.json",
                dict(
                    phase="complete",
                    decision=decision,
                    jobs={k: dict(done=True) for k in proofs},
                ),
            )
        dump(r.single.LEDGER, q)
        r.ledger.initialize()
        wave = r.ledger.claim()
        claim = r.ledger.check_wave(wave)
        assert len(claim["claims"]) == 1 and claim["mode"] == "measure"
        for k, c in claim["claims"].items():
            assert c["spec"]["ex"] == "E07"
            m = rd(r.ledger.CLAIMS / k / "manifest.json")
            assert active(c["spec"], m["selection29"], m["examples"]["E07"])
        assert r.ledger.claim() == wave
    assert r.single.LEDGER != old


class Rehearsal(unittest.TestCase):
    def test_solo_and_pair_in_separate_processes(self):
        for typ in ("blocked", "eligible"):
            subprocess.run([sys.executable, "-B", __file__, typ], check=True)

    def test_worker_patch(self):
        files = source()
        for file in ["serial29.py", "batch29.py"]:
            body = files[file]
            self.assertEqual(body.count("bind(trial,spec,package,meta)"), 1)
            self.assertLess(
                body.index("bind(trial,spec,package,meta)"), body.index("trial.update(")
            )
        self.assertIn("import serial29 as node", files["twin29.py"])
        self.assertIn("import batch29 as worker", files["station29.py"])

    def test_refuse_changed_file(self):
        with (
            patch.object(
                bridge.sequence,
                "command",
                return_value={Path(__file__).name: "changed"},
            ),
            patch.object(bridge, "SEND") as send,
        ):
            with self.assertRaises(AssertionError):
                bridge.sync([Path(__file__)])
            send.assert_not_called()


if __name__ == "__main__":
    assert sys.argv[1:] in (["blocked"], ["eligible"])
    simulate(sys.argv[1] == "blocked")
