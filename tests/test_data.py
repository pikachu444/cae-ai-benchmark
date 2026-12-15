import csv
import tempfile
import unittest
from pathlib import Path

import torch

from crashbench.data import CrashDataset, FIELDS, FieldStats, PARAM_DIM
from tests.fixtures import fixture_index


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = fixture_index()
        cls.train = CrashDataset(cls.index, examples=["E01"])
        cls.val = CrashDataset(cls.index, "val")

    def test_run_window_and_welds(self):
        self.assertEqual(len(self.train), 1)
        self.assertEqual(len(CrashDataset(self.index, "train", ["E05"])), 0)
        self.assertEqual(len(CrashDataset(self.index, "test")), 0)
        for data in (self.train, self.val):
            sample = data.sample(0, slice(1, 4))
            mesh = sample.mesh
            torch.testing.assert_close(sample.time, torch.tensor([0.45, 1.02, 1.53]))
            self.assertEqual(sample.params.shape, (PARAM_DIM,))
            self.assertEqual(sample.targets["displacement"].shape, (3, len(mesh.coords), 3))
            self.assertEqual(sample.targets["von_mises"].shape, (3, len(mesh.shells)))
            self.assertEqual(mesh.pairs.shape, (2, 2))
            self.assertTrue((mesh.material_id == 1).all())
            self.assertTrue(torch.equal(mesh.node_part[mesh.pairs], mesh.parts))
            self.assertTrue(torch.equal(mesh.node_part[mesh.shells], mesh.part_id[:, None].expand(-1, 4)))
            self.assertEqual(mesh.key, data[0].mesh.key)
        self.assertNotEqual(self.train[0].mesh.key, self.val[0].mesh.key)

    def test_train_only_moments_and_physical_roundtrip(self):
        stats = FieldStats.fit(self.train)
        y = self.train.sample(0, slice(None)).targets
        v = self.val.sample(0, slice(None)).targets
        with self.assertRaises(ValueError):
            FieldStats.fit(self.val)
        recovered = stats.physical(stats.normalize(v))
        for key in FIELDS:
            rows = y[key].flatten(0, 1)
            torch.testing.assert_close(stats.mean[key], rows.mean(0))
            torch.testing.assert_close(stats.std[key], rows.std(0, correction=0))
            self.assertFalse(torch.allclose(stats.mean[key], v[key].flatten(0, 1).mean(0)))
            torch.testing.assert_close(recovered[key], v[key])

    def test_few_shot_subsets_are_nested_and_do_not_change_validation(self):
        with tempfile.TemporaryDirectory(dir=self.index.parent) as tmp:
            path = Path(tmp) / "index.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["example", "run_id", "split"])
                for i in range(42):
                    writer.writerow(["E05_target", str(i), "train" if i < 41 else "val"])
            small = CrashDataset(path, limit=5).runs
            self.assertEqual(small, CrashDataset(path, limit=10).runs[:5])
            self.assertEqual(small, CrashDataset(path, limit=5).runs)
            self.assertEqual(CrashDataset(path, "val").runs[0].run_id, "41")
            with self.assertRaises(ValueError):
                CrashDataset(path, limit=42)
