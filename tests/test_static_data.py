"""The original random test set stays untouched by the Sobol validation holdout."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch
import zarr

from crashbench.data import CrashDataset, FieldStats
from tests.fixtures.static import static_root


class StaticDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_original_test_and_hashed_training_population(self):
        # Only metadata is needed to assign all 240 runs.
        folder = self.root / "E9_housing_press"
        folder.mkdir()
        ids = [f"h9_{i:03}" for i in range(240)]
        for i, run_id in enumerate(ids):
            store = folder / f"{run_id}.zarr"
            store.mkdir()
            meta = dict(zarr_format=3, node_type="group", attributes={"split": "train" if i < 200 else "test"})
            (store / "zarr.json").write_text(json.dumps(meta), encoding="utf-8")
        index = folder / "index.json"
        index.write_text(json.dumps({"runs": ids[::-1]}), encoding="utf-8")
        train, val, test = ({r.run_id for r in CrashDataset(self.root, split, ["E9"]).runs}
                            for split in ("train", "val", "test"))
        expected = sorted(ids[:200], key=lambda key: hashlib.sha256(f"20261215:{key}".encode()).digest())
        self.assertEqual(val, set(expected[:20]))
        self.assertEqual(train, set(expected[20:]))
        self.assertEqual(test, set(ids[200:]))
        index.write_text(json.dumps([{"path": f"{key}.zarr"} for key in ids]), encoding="utf-8")
        self.assertEqual(val, {r.run_id for r in CrashDataset(index, "val", seed=1).runs})

    def test_static_targets_named_inputs_and_train_only_scales(self):
        static_root(self.root)
        static_root(self.root, "E9_housing_press", train=1, test=1)
        train = CrashDataset(data_root=self.root, examples=["E8"])
        train.cache_ram = True
        test = CrashDataset(self.root / "index.csv", "test", ["E8"])
        self.assertEqual((len(train), len(test), len(CrashDataset(self.root, "test"))), (9, 2, 3))
        sample = train[0]
        mesh = sample.mesh
        self.assertEqual(mesh.tets.shape, (3, 10))
        self.assertEqual(mesh.part_id.tolist(), [1, 1, 2])
        self.assertEqual(mesh.pairs.shape, (0, 2))
        self.assertEqual(mesh.qoi, (1, 2))
        self.assertEqual(mesh.topology_key, train[1].mesh.topology_key)
        self.assertNotEqual(mesh.key, train[1].mesh.key)
        self.assertEqual(sample.time.item(), 0)
        self.assertEqual(set(sample.targets), {"displacement"})
        self.assertEqual(sample.targets["displacement"].shape, mesh.coords.shape)
        self.assertEqual(mesh.param_names, ("cte", "length", "modulus", "pressure", "thickness", "width"))
        stats = FieldStats.fit(train)
        self.assertEqual(set(stats.std), {"displacement"})
        rows = torch.stack([stats.normalize_params(s) for s in train])
        torch.testing.assert_close(rows.mean(0), torch.zeros(6), atol=2e-6, rtol=0)
        torch.testing.assert_close(rows.std(0, correction=0), torch.tensor([1., 1., 0., 1., 1., 1.]))
        self.assertGreater(stats.normalize_params(test[0])[-1], 5)

    def test_defensive_index_and_qoi_decoding(self):
        static_root(self.root, train=1, test=0)
        folder = self.root / "E8_chip_package_warpage"
        index = folder / "index.json"
        group = zarr.open_group(folder / "run_000.zarr", mode="r+")
        group.attrs["qoi"] = dict(node=2, component="uz", node_index_base=1)
        index.write_text(json.dumps({"samples": {"run_000": {}}}), encoding="utf-8")
        self.assertEqual(CrashDataset(index)[0].mesh.qoi, (1, 2))
        group.attrs["qoi"] = [0, 0]
        self.assertEqual(CrashDataset(folder)[0].mesh.qoi, (0, 0))
        group.attrs["qoi"] = [1, 3]
        with self.assertRaisesRegex(ValueError, "qoi"):
            CrashDataset(folder)[0]
        group.attrs["qoi"] = [0, 2]
        group["mesh/tets"][0, 0] = -1
        with self.assertRaisesRegex(ValueError, "node index"):
            CrashDataset(folder)[0]
        for records in (["run_000", "run_000.zarr"], ["../run_000"], [{}]):
            index.write_text(json.dumps(records), encoding="utf-8")
            with self.assertRaises(ValueError):
                CrashDataset(index)
