"""Offline checks only. No remote writes, GPU steps or new reservations."""

from unittest import TestCase, main
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import inspect
from context import rd, sha, rows
from assign22 import (
    Y,
    FIRST,
    WANTED,
    MODELS,
    HEAVY,
    ALL,
    PLAN,
    NEW,
    prioritize,
    active,
    candidate,
    promote,
)
from owners21 import O, remaining, claim, FIXED
from queue21 import need
from gate16 import allocate, estimates
from forecast22 import compute
from register22 import pauses, PC, KG, check_pair
from io22 import write
import node22, node21


class Allocation(TestCase):
    def setUp(self):
        self.ledger = rd(Y / "prior.json")
        prioritize(self.ledger)

    def test_protect_prior(self):
        protected = rd(Y / "split.json")["protected"]
        self.assertEqual(len(protected), 8)
        self.assertTrue(set(protected).isdisjoint(ALL))
        self.assertEqual(len([v for v in protected if "lite" in v]), 4)

    def test_priority(self):
        self.assertEqual(
            [ALL[k]["model"] for k in WANTED], [m for m in MODELS for _ in range(13)]
        )
        self.assertEqual(active(self.ledger), FIRST)
        self.assertIsNone(candidate(self.ledger))
        for i, k in enumerate(WANTED):
            if i:
                self.assertEqual(candidate(self.ledger), k)
                self.assertTrue(
                    promote(self.ledger, k, 3 * 10**9, rd(NEW)["peak"][ALL[k]["model"]])
                )
            self.assertIsNone(candidate(self.ledger))
            self.ledger["claims"][k]["verified"] = True
        self.assertIsNone(candidate(self.ledger))

    def test_lite_memory(self):
        peak = rd(NEW)["peak"]["lite-5M"]
        self.assertEqual(peak, 1693601792)
        self.assertFalse(node22.admits(peak + 499999999, peak))
        self.assertTrue(node22.admits(peak + 500000000, peak))
        for k in WANTED[:26]:
            self.ledger["claims"][k].update(owner="pc", verified=True)
        key = candidate(self.ledger)
        self.assertIsNone(promote(self.ledger, key, peak + 499999999, peak))
        self.assertFalse(active(self.ledger))
        self.assertTrue(promote(self.ledger, key, peak + 500000000, peak))

    def test_all_kaggle_claims_disjoint(self):
        nums = Counter()
        for n in rd(PLAN):
            jobs = remaining(n, self.ledger)
            self.assertTrue(all(allocate(jobs, estimates())[0]))
            self.assertLessEqual(need(n, jobs), 42000)
            self.assertTrue(set(j["model"] for j in jobs) <= HEAVY)
            self.assertFalse(set(s["id"] for s in jobs) & set(WANTED))
            nums.update(s["role"] for s in jobs)
            claim(self.ledger, jobs, "kaggle", n)
        self.assertEqual(nums, Counter(main=55, pilot=6))
        self.assertEqual(set(self.ledger["claims"]), set(ALL))

    def test_late_priority_never_steals(self):
        q = rd(Y / "prior.json")
        wave = "cae-v16-r19-e03"
        tasks = remaining(wave, q)
        claim(q, tasks, "kaggle", wave)
        prioritize(q)
        self.assertTrue(all(q["claims"][s["id"]]["owner"] == "kaggle" for s in tasks))

    def test_jobs_identical(self):
        p = rd(NEW)
        self.assertEqual(p["commit"], FIXED)
        self.assertNotIn(FIRST, p["jobs"])
        self.assertEqual({k: ALL[k] for k in WANTED if k != FIRST}, p["jobs"])
        self.assertEqual(sha(NEW), rd(Y / "split.json")["manifest"])
        for k, v in p["jobs"].items():
            self.assertEqual((v["updates"], v["batch"], v["seed"]), (8000, 1, 41))
        self.assertEqual(sha(node22.__file__), p["files"]["node22.py"])

    def test_optimizer_loop_frozen(self):
        def loop(m):
            return (
                inspect.getsource(m.run)
                .split("while len(trace) < 40:")[1]
                .split("target = ")[0]
            )

        self.assertEqual(loop(node21), loop(node22))


class Disk(TestCase):
    def test_transient_lock(self):
        original = Path.replace
        count = []

        def replace(p, t):
            count.append(p)
            if len(count) < 3:
                raise PermissionError()
            return original(p, t)

        with TemporaryDirectory() as d, patch.object(Path, "replace", replace):
            p = Path(d) / "state.json"
            write(p, {"step": 3940})
            self.assertEqual(rd(p)["step"], 3940)
            self.assertEqual(len(count), 3)
            self.assertEqual(len(set(count)), 1)

    def test_permanent_denial_preserves_state(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            p.write_text('{"step":3930}')
            with (
                patch.object(Path, "replace", side_effect=PermissionError),
                patch("io22.time.sleep"),
            ):
                with self.assertRaises(PermissionError):
                    write(p, {"step": 3940})
            self.assertEqual(rd(p)["step"], 3930)
            self.assertEqual(len(list(Path(d).glob("*.pending"))), 1)

    def test_replay(self):
        cfg = rd(Y / "recover22.json")
        self.assertEqual(cfg["step"], 3600)
        self.assertEqual(
            cfg["previous"]["resume-12.pt"], sha(Y / "incident/resume-12.pt")
        )
        self.assertEqual(rd(Y / "incident/state.tmp")["step"] - cfg["step"], 340)
        result = rd(O / FIRST / "result.json")
        self.assertEqual(cfg["job"]["run_id"], result["run_id"])
        self.assertEqual(
            list(range(200, 8001, 200)), [r["step"] for r in result["trace"]]
        )
        self.assertEqual(
            rd(O / FIRST / "verified.json")["result"], sha(O / FIRST / "result.json")
        )


class Cost(TestCase):
    def test_pause_decomposition(self):
        es = [
            dict(kind=k, t=t)
            for k, t in (("pause", 12), ("launch", 26), ("ready", 32), ("pause", 60))
        ]
        for n, wait, reload in [(1, 53, 0), (2, 14, 39), (3, 14, 6), (4, 19, 6)]:
            a = pauses(es[:n], 65)
            self.assertEqual(
                (a["ram_wait_s"], a["ram_reload_measured_s"]), (wait, reload)
            )

    def test_e01_times(self):
        a = rows(Y / "runs" / FIRST / "validation.csv")[0]
        self.assertEqual(a["machine"], PC)
        self.assertEqual(int(a["ram_stops"]), 12)
        self.assertAlmostEqual(float(a["ram_wait_s"]), 30.525573, places=5)
        r = rd(O / FIRST / "result.json")
        self.assertAlmostEqual(
            float(a["wall_s_step"]), (r["ended"] - r["started"]) / 8000
        )
        self.assertGreater(float(a["wall_s_step"]), float(a["compute_s_step"]))

    def test_machine_provenance(self):
        for v in rows(Y / "validation.csv"):
            d = Y / "runs" / v["id"]
            r = rd(d / "run.json")
            self.assertIn(r["machine"], (KG, PC))
            self.assertEqual(r["machine"], v["machine"])
            self.assertEqual(rows(d / "validation.csv")[0]["machine"], v["machine"])

    def test_comparison_guard(self):
        r = rows(Y / "validation.csv")[0]
        self.assertEqual(check_pair(r, r), 1.0)
        v = rows(Y / "validation.csv")[0]
        self.assertEqual(check_pair(dict(v, seconds=1), dict(v, seconds=2)), 0.5)
        for field, value in [
            ("machine", "different"),
            ("ex", "different"),
            ("role", "probe"),
            ("updates", 200),
        ]:
            with self.assertRaises(ValueError):
                check_pair(v, {**v, field: value})

    def test_cost_snapshot(self):
        out = compute(rd(Y / "eta-input.json"))
        self.assertEqual(rd(Y / "eta.json"), out)
        self.assertEqual(sum(s["main"] for s in out["kaggle"]["sessions"]), 59)
        self.assertEqual(len(out["laptop"]["planned"]), 39)
        self.assertGreater(out["scenarios"][1]["eta"], out["scenarios"][0]["eta"])
        for r in out["laptop"]["planned"]:
            if r["stage"] == "reserved":
                self.assertEqual(r["measured_compute_s_step"], "")

    def test_node_count(self):
        sizes = rd(Y / "mesh/sizes.json")
        self.assertEqual(sizes["E01"]["nodes"]["max"], 3289)
        self.assertEqual(sizes["09"]["nodes"]["max"], 19568)
        self.assertGreater(sizes["E03"]["nodes"]["min"], sizes["E01"]["nodes"]["max"])


if __name__ == "__main__":
    main()
