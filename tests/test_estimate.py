from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
import tempfile
import unittest

from crashbench.cli import main


class EstimateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.index = self.root / "index.csv"
        self.index.write_text(
            "example,run_id,split,plan_split,nodes,frames\n"
            "E01_tube,a,train,train,100,\n"
            "E01_tube,b,train,ood,500,50\n"
            "E01_tube,c,train,contact_study,100,4\n"
            "E01_tube,d,val,val,400,5\n"
            "E02_other,e,train,train,200,5\n"
            "E02_other,f,train,train,300,20\n",
            encoding="utf-8",
        )

    def estimate(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["estimate", "--data-root", str(self.root), *args]), 0)
        return list(csv.DictReader(io.StringIO(output.getvalue())))

    def test_measured_rates_and_ar_windows_from_csv_alone(self):
        rows = self.estimate("--examples", "E01", "--max-epochs", "3")
        self.assertEqual(len(rows), 7)
        by_model = {row["model"]: row for row in rows}
        self.assertEqual(by_model["meshgraphnet_ar"]["samples_per_epoch"], "8")
        for model, rate in {"meshgraphnet_ar": "4.6", "meshgraphnet": "10.6",
                            "transolver": "31", "crashtral_s": "235"}.items():
            self.assertEqual(by_model[model]["samples_per_second"], rate)
        row = by_model["crashtral_s"]
        self.assertEqual(row["train_runs"], "1")
        self.assertEqual(row["assumed_frame_counts"], "1")
        self.assertEqual(row["samples_per_epoch"], "8")
        self.assertAlmostEqual(float(row["gpu_hours"]), (3 * 8 / 235 + 60) / 3600)
        longer, = self.estimate("--examples", "E01", "--models", "meshgraphnet_ar", "--rollout-steps", "4")
        self.assertEqual(longer["samples_per_epoch"], "6")
        self.assertEqual(longer["samples_per_second"], "2.3")

    def test_weight_cost_by_actual_sample_count_and_nodes(self):
        row, = self.estimate("--examples", "E02", "--models", "meshgraphnet", "--max-epochs", "2",
                             "--samples-per-second", "meshgraphnet=10", "--gpu-factor", "0.5",
                             "--overhead-min", "0")
        self.assertEqual(row["samples_per_epoch"], "13")
        self.assertEqual(row["assumed_frame_counts"], "0")
        self.assertAlmostEqual(float(row["gpu_hours"]), 2 * (5 * 2 + 8 * 3) / 5 / 3600)

    def test_all_frames_uses_store_metadata_and_preserves_priority(self):
        folder = self.root / "E01_tube" / "a.zarr" / "time"
        folder.mkdir(parents=True)
        (folder / ".zarray").write_text('{"shape":[11]}', encoding="utf-8")
        rows = self.estimate("--examples", "E02", "E01..E02", "--models", "transolver",
                             "--frames-per-run-per-epoch", "all")
        self.assertEqual([(r["example"], r["samples_per_epoch"]) for r in rows],
                         [("E02", "25"), ("E01", "11")])
        self.assertEqual(rows[1]["assumed_frame_counts"], "0")

    def test_invalid_rate_is_rejected(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.estimate("--samples-per-second", "crashtral_s=nan")
