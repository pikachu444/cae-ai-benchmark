"""Offline regression tests. Intentionally do not import model or scoring modules."""

import ast, copy, math, unittest
from collections import Counter
from pathlib import Path
from budget23 import extrapolate
from curves23 import (
    BASES,
    MODELS,
    SOURCES,
    D,
    OUT,
    baseline,
    curve,
    groups,
    raw,
    read,
    rows,
    reduction,
    verify_cases,
)
from report23 import analyze, finish_counts


def fixture():
    trace = [dict(step=i, relative_pct=3.0, rmse_mm=0.5) for i in range(200, 8001, 200)]
    trace[29]["relative_pct"] = 10.0
    trace[34]["relative_pct"] = 5.0
    trace[38]["relative_pct"] = 2.0
    trace[39]["relative_pct"] = 4.0
    return dict(
        spec={"role": "main"},
        updates=8000,
        samples=8000,
        trace=trace,
        relative_pct=4.0,
        rmse_mm=0.5,
        convergence="no_plateau_at_N",
    )


class Endpoints(unittest.TestCase):
    def test_relative_not_points(self):
        self.assertAlmostEqual(reduction(20.0, 19.0), 5.0)
        self.assertEqual(reduction(1.0, 0.0), 100.0)

    def test_negative_when_worse(self):
        self.assertAlmostEqual(reduction(5.0, 6.0), -20.0)

    def test_non_finite(self):
        for x, y in [(0, 3), (math.nan, 2), (2, math.inf), (4, -1)]:
            with self.assertRaises(ValueError):
                reduction(x, y)

    def test_final_not_best(self):
        result = curve(fixture())
        self.assertEqual((result["drop2000"], result["drop1000"]), (60.0, 20.0))
        self.assertEqual((result["best_step"], result["v8000"]), (7800, 4.0))

    def test_gaps_and_duplicates(self):
        for key in (29, 34, 39):
            r = fixture()
            r["trace"][key]["step"] = r["trace"][key - 1]["step"]
            with self.assertRaises(ValueError):
                curve(r)

    def test_missing_and_partial(self):
        for key in ("trace", "role", "updates", "samples", "relative_pct"):
            r = fixture()
            if key == "trace":
                r[key].pop()
            elif key == "role":
                r["spec"][key] = "pilot"
            else:
                r[key] = 800
            with self.assertRaises(ValueError):
                curve(r)

    def test_strict_threshold(self):
        self.assertEqual(finish_counts([dict(drop2000=5.0, drop1000=5.001)]), (0, 1))


class SavedBaselines(unittest.TestCase):
    def setUp(self):
        self.raw = rows(D / "baselines/E01/cases.csv")

    def test_e01_means(self):
        stats, _, _ = baseline("E01")
        self.assertEqual((stats["train"], stats["cases"], stats["exact"]), (96, 12, 12))
        for k, x, y in zip(
            BASES,
            [100.0, 131.291595669, 119.321081459],
            [16.8670848076, 16.4219489429, 12.2225530954],
        ):
            self.assertAlmostEqual(stats[k], x, places=7)
            self.assertAlmostEqual(stats[k + "_mm"], y, places=7)

    def test_duplicate_and_wrong_reference(self):
        for col in ("id", "components", "ref_mm2", "relative_pct"):
            data = copy.deepcopy(self.raw)
            data[1][col] = (
                "not-in-split"
                if col == "id"
                else ("nan" if col == "relative_pct" else "123")
            )
            with self.assertRaises(ValueError):
                groups(data, "E01")
        with self.assertRaises(ValueError):
            groups(self.raw + [self.raw[0]], "E01")

    def test_clock_and_mask(self):
        _, g, features = baseline("E01")
        job = read(OUT / "review21/r16-p1_dynamic-transolver-E01-s41/result.json")
        verify_cases(job, g, features, 2)
        with self.assertRaises(ValueError):
            verify_cases(job, g, features, 0.5)
        job["validation"][0]["components"] += 3
        with self.assertRaises(ValueError):
            verify_cases(job, g, features, 2)

    def test_no_weights_or_predictions(self):
        for ext in ("pt", "npz", "py", "zarr", "bin"):
            with self.assertRaises(ValueError):
                raw(OUT / ("invalid." + ext))
        with self.assertRaises(ValueError):
            raw(OUT / "../conf/decision_v10.json")


class AllRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cur, cls.old, cls.cost, cls.doc = analyze()

    def test_cohorts(self):
        keys = {r["id"] for r in self.cur}
        self.assertEqual(keys, {x["id"] for x in rows(OUT / "review22/validation.csv")})
        self.assertTrue(keys.isdisjoint({r["id"] for r in self.old}))
        self.assertEqual(Counter(r["scope"] for r in self.old), {"excluded": 49})
        self.assertEqual(Counter(r["curve_ms"] for r in self.old), {0.5: 42, 2: 7})
        self.assertEqual(finish_counts(self.old), (28, 15))

    def test_curve_not_replayed_endpoint(self):
        v = next(r for r in self.old if r["model"] == "transolver" and r["ex"] == "E03")
        self.assertNotAlmostEqual(v["v8000"], v["common_pct"])
        self.assertAlmostEqual(v["drop2000"], 100 * (1 - v["v8000"] / v["v6000"]))

    def test_recorded_six(self):
        for e, m, a, b in [
            ("E01", "transolver", 1.53, 0.80),
            ("E03", "transolver", 10.57, 1.04),
            ("E08", "transolver", 2.85, 1.30),
            ("E08", "meshgraphnet", 3.74, 1.43),
            ("E09", "meshgraphnet", 5.21, 1.29),
            ("E09", "transolver", 10.96, 3.21),
        ]:
            r = next(r for r in self.cur if (r["ex"], r["model"]) == (e, m))
            self.assertEqual((round(r["drop2000"], 2), round(r["drop1000"], 2)), (a, b))
            self.assertAlmostEqual(r["common_pct"], r["v8000"])

    def test_all_references(self):
        for r in self.cur + self.old:
            self.assertEqual(r["zero"], 100.0)
            self.assertTrue(all(r[k + "_mm"] > 0 for k in BASES))
        self.assertEqual(self.doc.count("|100.000|"), len(self.cur) + len(self.old))

    def test_budget(self):
        self.assertEqual(set(self.cost["hours"]), set(MODELS))
        self.assertAlmostEqual(sum(self.cost["slots"]), self.cost["total"])
        self.assertAlmostEqual(self.cost["total"], 5.3347537247)
        self.assertLess(self.cost["lower"], self.cost["total"])
        self.assertGreater(self.cost["upper"], self.cost["total"])

    def test_validation_frequency(self):
        r = dict(
            device="Tesla T4",
            spec=dict(id="x", batch=1),
            updates=800,
            seconds=80.0,
            validation_s=2.0,
            trace=[{}],
        )
        self.assertAlmostEqual(extrapolate(dict(id="x", **r), r), 1760 / 3600)
        r["device"] = "RTX3060"
        with self.assertRaises(ValueError):
            extrapolate(dict(id="x", **r), r)

    def test_table_column_counts(self):
        width = None
        for row in self.doc.splitlines():
            if not row.startswith("|"):
                width = None
                continue
            if width is None:
                width = row.count("|")
            self.assertEqual(row.count("|"), width)

    def test_threshold_uses_full_precision(self):
        self.assertEqual(
            finish_counts([dict(drop2000=5.0002, drop1000=4.9998)]), (1, 0)
        )

    def test_source_separation(self):
        self.assertEqual(len(self.old), len(set(r["id"] for r in self.old)))
        self.assertTrue(all(r["scope"] == "current" for r in self.cur))
        self.assertTrue(
            all(r["curve_ms"] == 2 for r in self.cur if r["track"] == "p1_dynamic")
        )
        self.assertTrue(
            all(
                r["curve_ms"] == 0.5
                for r in self.old
                if r["model"] != "meshgraphnet_ar"
            )
        )

    def test_one_baseline_triplet_per_case(self):
        for ex in ("E01", "E08", "E09"):
            data, by, features = baseline(ex)
            self.assertEqual(data["cases"], data["exact"])
            self.assertEqual(set(by), set(BASES))
            for rid in by["zero"]:
                self.assertEqual(
                    int(by["zero"][rid]["components"]), int(features[rid]["components"])
                )

    def test_imports(self):
        for name in ("curves23", "budget23", "report23"):
            tree = ast.parse(Path(__file__).with_name(name + ".py").read_text())
            imports = set()
            for x in ast.walk(tree):
                if isinstance(x, ast.Import):
                    imports.update(a.name for a in x.names)
                if isinstance(x, ast.ImportFrom):
                    imports.add(x.module)
            self.assertFalse(
                imports
                - {
                    "pathlib",
                    "statistics",
                    "hashlib",
                    "json",
                    "csv",
                    "math",
                    "io",
                    "argparse",
                    "subprocess",
                    "datetime",
                    "budget23",
                    "curves23",
                }
            )
        self.assertEqual({Path(k).suffix for k in SOURCES}, {".csv", ".json"})


if __name__ == "__main__":
    unittest.main()
