"""Use archived Kaggle fields to test the CPU scorer without touching any source artifact."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from context import V, rd, rows, sha
from score21 import rescore


class Replay(unittest.TestCase):
    def replay(self, model):
        wave = V / "out/review10/cae-v16-nemo-impact"
        self.assertEqual(sha(wave / "scored.csv"), rd(wave / "verified.json")["scored"])
        tests = [r for r in rows(wave / "scored.csv") if r["model"] == model]
        self.assertEqual({v["ex"] for v in tests}, {"E08", "E09"})
        for row in tests:
            key = row["id"]
            folder = wave / "received"
            result = rd(folder / (key + ".json"))
            cp = folder / (key + ".pt")
            self.assertEqual(sha(cp), result["checkpoint_sha256"])
            restored = torch.load(cp, mmap=True, map_location="cpu", weights_only=True)
            for k in (
                "trace",
                "config_sha256",
                "updates",
                "samples",
                "supervised_times",
                "run_id",
                "spec",
                "commit",
                "session",
            ):
                self.assertEqual(result[k], restored[k])
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "fields.pt"
                path.symlink_to(folder / (key + ".fields.pt"))
                self.assertEqual(sha(path), result["fields_sha256"])
                score = rescore(row["ex"], result, path, False)
                self.assertEqual(score["detail"], row["detail"])
                for a, b in [
                    ("case_pct", "relative_pct"),
                    ("case_mm", "rmse_mm"),
                    ("pooled_mm", "node_rmse_mm"),
                ]:
                    self.assertAlmostEqual(score[a], result[b], places=8)

    def test_transolver(self):
        self.replay("transolver")

    def test_mgn(self):
        self.replay("meshgraphnet")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
