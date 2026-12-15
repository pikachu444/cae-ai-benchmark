"""Exercise the crash recipe layout without a solver or a training job."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import zarr

from crashbench.data.physicsnemo_export import export


class TestPhysicsNeMoExport(unittest.TestCase):
    def setUp(self):
        logs = Path(__file__).resolve().parents[2] / "logs"
        logs.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=logs)
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "study.zarr"
        self.target = Path(folder.name) / "recipe" / "sample.zarr"
        self.study = zarr.open_group(self.source, mode="w-", zarr_format=2)
        self.coords = np.arange(30, dtype=np.float32).reshape(10, 3)
        self.delta = np.zeros((3, 10, 3), dtype=np.float32)
        self.delta[1:, :, 2] = [[-2], [-3]]
        self.study.create_array("time", data=np.array([0, 0.5, 1], np.float32))
        self.study.create_array("mesh/coords", data=self.coords)
        self.study.create_array("fields/displacement", data=self.delta)
        self.study.create_array("mesh/thickness", data=np.array([1, 3, 4], np.float32))
        self.study.create_array("mesh/shells", data=np.array(
            [[0, 1, 4, 3], [1, 2, 5, 4], [6, 7, 8, 9]], np.int32))
        self.study.create_array("connectors/pairs", data=np.array([[9, 0]], np.int32))

    def test_reader_layout(self):
        export(self.source, self.target)
        store = zarr.open(self.target, mode="r")
        self.assertEqual(set(store.keys()), {"mesh_pos", "edges", "thickness"})
        np.testing.assert_array_equal(store["mesh_pos"][:], self.coords + self.delta)
        self.assertEqual(store["mesh_pos"].chunks, (1, 10, 3))
        self.assertEqual(store.attrs["time_ms"], [0, 0.5, 1])
        np.testing.assert_array_equal(store["thickness"][:], [1, 2, 3, 1, 2, 3, 4, 4, 4, 4])
        self.assertCountEqual(store["edges"][:].tolist(), [
            [0, 1], [1, 4], [3, 4], [0, 3], [1, 2], [2, 5], [4, 5],
            [6, 7], [7, 8], [8, 9], [6, 9], [0, 9],
        ])
        with self.assertRaises(FileExistsError):
            export(self.source, self.target)

    def test_invalid_frame_is_not_published(self):
        self.study["fields/displacement"][2, 4, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "frame 2"):
            export(self.source, self.target)
        self.assertFalse(self.target.exists())

    def test_invalid_weld(self):
        self.study["connectors/pairs"][0, 0] = len(self.coords)
        with self.assertRaisesRegex(ValueError, "missing node"):
            export(self.source, self.target)
