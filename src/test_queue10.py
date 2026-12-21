"""No submissions, optimizer steps or independent responses in the release tests."""

from context import V, rd, rows
from grid10 import candidates, assign, second, select
from roster10 import schedule, P, PREV
import unittest, tempfile, random
from pathlib import Path
from unittest.mock import patch
import torch
import runner10


class Queue(unittest.TestCase):
    def setUp(self):
        self.p = rd(P)
        self.rates = self.p["lr"]["anchors"]
        self.plan = dict(
            base=[
                dict(
                    spec=dict(
                        model=r["model"],
                        ex=r["ex"],
                        rate=float(r["rate"]),
                        role="lr",
                        updates=800,
                    ),
                    relative_pct=float(r["relative_pct"]),
                    updates=800,
                )
                for r in rows(PREV)
                if r["role"] == "lr"
            ],
            extensions=self.p["lr"]["extension"],
            speeds={m: {e: 1 for e in self.p["lr"]["examples"]} for m in self.rates},
        )
        self.jobs = candidates(self.plan["extensions"], 1)
        self.plan["slots"] = assign(self.jobs, self.plan["speeds"])

    def test_first(self):
        self.assertEqual(len(self.jobs), 30)
        self.assertEqual(len(set(s["id"] for s in self.jobs)), 30)
        self.assertTrue(
            all(
                s["batch"] == 1 and s["seed"] == 41 and s["updates"] == 800
                for s in self.jobs
            )
        )
        v = select(self.plan, [])
        self.assertEqual(v["figconvunet"]["validation"][-1]["E03"], 42.62735817870563)
        self.assertEqual({k for k in v if v[k]["edge"]}, set(self.plan["extensions"]))
        self.assertNotIn("lite-5M", self.plan["extensions"])

    def test_conditional(self):
        obs = [
            dict(
                spec=s,
                updates=800,
                relative_pct=1.0e-6
                / (
                    s["rate"]
                    if s["model"] not in ("meshgraphnet_ar", "geotransolver")
                    else 1.0
                ),
            )
            for s in self.jobs
        ]
        extra = [s for q in second(self.plan, obs) for s in q]
        self.assertEqual(len(extra), 18)
        self.assertEqual(
            {r["rate"] for r in extra}, {0.0032, 0.0016, 0.0024, 0.0000125}
        )
        self.assertEqual(
            second(self.plan, [dict(x, relative_pct=9999.0) for x in obs]), [[], []]
        )
        with self.assertRaises(ValueError):
            candidates({}, 3)
        with self.assertRaises(ValueError):
            second(self.plan, obs[:-1])
        with self.assertRaises(ValueError):
            select(self.plan, obs + obs[:1])

    def test_mains(self):
        groups = schedule(self.p, self.rates)
        specs = [s for g in groups.values() for q in g["slots"] for s in q]
        self.assertEqual(len(specs), 102)
        for track, count in (
            ("p1_dynamic", 70),
            ("p1_static", 12),
            ("p2_collision", 14),
            ("p2_phone", 6),
        ):
            self.assertEqual(sum(s["track"] == track for s in specs), count)
        self.assertEqual(sum(s["updates"] * s["batch"] for s in specs), 816000)
        self.assertEqual(len({(s["track"], s["model"], s["ex"]) for s in specs}), 102)

    def test_all_updates_and_final_checkpoint(self):
        class Dummy:
            def __init__(self):
                self.samples = self.supervised = 0
                self.pool = self.schedules = self.opts = []
                self.model = torch.nn.Identity()
                self.aug = self.order = random.Random(42)
                self.meta = {"val": ["validation"]}

            def update(self, i):
                self.samples += 1
                self.supervised += 12
                return 1.0

            def validation(self, cb):
                cb()
                return [
                    dict(
                        id="validation",
                        rel_pct=1.0,
                        rmse_mm=1.0,
                        components=10,
                        sse_mm2=10,
                    )
                ]

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(runner10, "materialize", return_value=Dummy()),
            patch.object(runner10.torch, "cuda") as cuda,
        ):
            cuda.get_rng_state.return_value = torch.zeros(1)
            cuda.max_memory_allocated.return_value = 1024
            spec = schedule(self.p, self.rates)["bend"]["slots"][0][0]
            w = Path(d) / "gpu0"
            w.mkdir()
            row = runner10.train(None, spec, "cpu", lambda j: None, w, {}, {}, self.p)
            self.assertEqual(row["convergence"], "plateau_observed")
            self.assertEqual(row["samples"], 8000)
            self.assertEqual(row["supervised_times"], 96000)
            self.assertEqual(len(row["trace"]), 40)
            self.assertEqual(
                torch.load(w.parent / (spec["id"] + ".pt"), weights_only=True)[
                    "updates"
                ],
                8000,
            )
