import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from telemetry25 import stream, overlap, timeslices
from report25 import signed, rd, LEDGER, measured, ORDER, projected
import time


class Evidence(unittest.TestCase):
    def test_truncated_stream(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            path.write_bytes(b'{"x": 1}\n{"x"')
            self.assertEqual(list(stream(path)), [dict(x=1)])

    def test_matching(self):
        before = {"top": [[7, 1, "X"], [6, 2, "Y"], [5, 3, "Z"]]}
        after = {"top": [[10, 2, "Y"], [9, 3, "N"]]}
        self.assertEqual(overlap(before, after), [None, 4, None])

    def test_no_conclusion_from_one_high_interval(self):
        frames = []
        for i in range(4):
            sample = dict(
                hard_s=12 if i == 3 else 0,
                s_step=0.3 if i == 3 else 0.1,
                private=10,
                ws=5,
                cpu_s=1.0,
                read_s=0.0,
                stage="training",
            )
            frames.append(
                dict(
                    t=i * 5,
                    top=[],
                    jobs={"a": sample},
                    free=321,
                    compression_ws=0,
                    pagefile_used=0,
                    other_private_ws=12,
                    hard_s=15,
                )
            )
        self.assertIsNone(timeslices(frames, "a")["ratio"])
        frames[2]["jobs"]["a"].update(s_step=0.3, hard_s=12)
        self.assertAlmostEqual(timeslices(frames, "a")["ratio"], 3)

    def test_do_not_count_importing_worker_as_a_reclaimed_app(self):
        left = dict(
            t=0,
            top=[[8, 1, "A"]],
            jobs={},
            free=88,
            compression_ws=0,
            pagefile_used=0,
            other_private_ws=8,
            hard_s=0,
        )
        loading = dict(
            left, t=5, top=[[90, 3, "trial"], [8, 1, "A"]], other_private_ws=98
        )
        final = dict(left, t=10, jobs={"a": dict(private=25, ws=10, stage="ready")})
        summary = timeslices([left, loading, final], "a", started=2.0)
        self.assertEqual(summary["rank_deltas"], [0])
        self.assertEqual(summary["other_ws_delta"], 0)
        self.assertTrue(summary["prior_to_launch"])

    def test_render_existing_devices(self):
        import snapshot25
        from unittest.mock import patch

        with (
            patch.object(snapshot25, "signed", return_value=signed(rd(LEDGER))),
            patch.object(snapshot25, "rd", wraps=rd) as loader,
        ):
            # A fresh report and an unchanged registry must agree.
            if rd(snapshot25.OUT / "summary.json")["certified"] != len(
                signed(rd(LEDGER))
            ):
                self.skipTest("new score received since last publication")
            text = snapshot25.render()
            self.assertIn("| MGN | Kaggle T4", text)
            self.assertIn("| lite-5M | RTX3060", text)
            self.assertTrue(loader.called)

    def test_only_main(self):
        data = signed(rd(LEDGER))
        self.assertGreaterEqual(len(data), 8)
        self.assertEqual(len(set(v["id"] for v in data)), len(data))
        for r in data:
            self.assertTrue(
                all(r[x] > 0 for x in ["zero", "train_mean", "matched_mean"])
            )
            self.assertEqual(
                r["updates"] if type(r["updates"]) == int else int(r["updates"]), 8000
            )
            self.assertEqual(r["split"], "validation")

    def test_probes(self):
        measurements = measured()
        self.assertEqual(set(measurements), set(ORDER))
        self.assertTrue(
            all(
                v["allocated"] > 0 and v["peak"] > 0 and v["s_step"] > 0
                for v in measurements.values()
            )
        )

    def test_eta_scopes(self):
        q = rd(LEDGER)
        forecast = projected(q, signed(q), measured(), time.time())
        self.assertTrue(forecast["uncalibrated_other_tracks"])
        self.assertIn("p1_dynamic", forecast["hours"])
        for m in forecast["e08"]:
            self.assertIn(m, ORDER)
            self.assertNotIn(m, [x["model"] for x in signed(q) if x["ex"] == "E08"])


if __name__ == "__main__":
    unittest.main()
