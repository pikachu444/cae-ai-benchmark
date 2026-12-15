"""Small OpenCourant-style ASCII animations, independent of private pilot files."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import zarr

from sims.to_zarr import bumper_exit_ms, convert, verify


def animation(step):
    # Three quads in reverse deck order, followed by a rigid-body display link.
    ids = [*range(9, 13), *range(5, 9), *range(1, 5), 13]
    corners = ["0 0", "1 0", "1 1", "0 1"]
    xyz = [f"{corners[i % 4]} {i // 4 - step * nid}" for i, nid in enumerate(ids)]
    zero = "0 0 0 0 0 0 0 0 0"
    return "\n".join([
        "# vtk DataFile Version 3.0", "test", "ASCII", "DATASET UNSTRUCTURED_GRID",
        "FIELD FieldData 1", "TIME 1 1 double", str(0.05 * step), "POINTS 13 float", *xyz,
        "CELLS 4 18", "4 0 1 2 3", "4 4 5 6 7", "4 8 9 10 11", "2 0 12",
        "CELL_TYPES 4", "9 9 9 3", "POINT_DATA 13",
        "SCALARS NODE_ID int 1", "LOOKUP_TABLE default", " ".join(map(str, ids)),
        "VECTORS Displacement float", *(f"0 0 {-step * nid}" for nid in ids),
        "CELL_DATA 4", "SCALARS ELEMENT_ID int 1", "LOOKUP_TABLE default", "3 2 1 0",
        "SCALARS PART_ID int 1", "LOOKUP_TABLE default", "2 3 1 2",
        "SCALARS EROSION_STATUS int 1", "LOOKUP_TABLE default", "0 1 1 0",
        "SCALARS 2DELEM_Plastic_Strain float 1", "LOOKUP_TABLE default", "0 0.2 0.1 0",
        "TENSORS 2DELEM_Stress_(upper) float", zero, "0 1 0 1 0 0 0 0 0", zero, zero,
        "TENSORS 2DELEM_Stress_(lower) float", zero, zero, "-2 0 0 0 0 0 0 0 0", zero, "",
    ])


class TestZarr(unittest.TestCase):
    def test_bumper_exit_requires_complete_loss_of_vertical_overlap(self):
        xyz = np.zeros((4, 3))
        xyz[:, 1] = [-25, 25, -40, 40]
        part = np.array([1, 1, 2, 2])
        times = np.array([0, 0.5, 1.0])
        disp = np.zeros((3, 4, 3))
        disp[1:, :2, 1] = -65
        self.assertIsNone(bumper_exit_ms(times, xyz, part, disp))
        disp[2, :2, 1] = -66
        self.assertEqual(bumper_exit_ms(times, xyz, part, disp), 1.0)

    def setUp(self):
        logs = Path(__file__).resolve().parents[2] / "logs"
        logs.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=logs)
        self.addCleanup(tmp.cleanup)
        self.run_dir = folder = Path(tmp.name)
        self.path = folder / "example.zarr"
        self.meta = {
            "run_id": "example", "example": "assembly", "units": "mm ms kg kN",
            "nodes": 12, "elements": 3, "part_id": [1, 3, 2], "thickness": [1, 2, 1],
            "parts": [{"id": i, "rigid": i == 2} for i in (1, 2, 3)],
            "params": {"end_time": 0.1, "mass": 6.5}, "animation_ms": 0.05, "history_ms": 0.05,
            "connectors": [{"nodes": [2, 7], "parts": [1, 3]}],
        }
        (folder / "example.k").touch()
        (folder / "example.json").write_text(json.dumps(self.meta), encoding="utf-8")
        (folder / "timing.json").write_text('{"vtk_files": 3, "total_s": 5}', encoding="utf-8")
        (folder / "history.csv").write_text(
            "time_ms,impactor_force_z_kN,impactor_velocity_z_m_s,internal_J,kinetic_J,hourglass_J\n"
            "0,0,-4,0,8,0\n0.05,1,-2,5,3,0\n0.1,2,0,8,0,0\n", encoding="utf-8")
        for i in range(3):
            (folder / f"exampleA{i+1:03d}.vtk").write_text(animation(i), encoding="ascii")

    def test_round_trip_with_reordered_ids_weld_and_inactive_rigid_tool(self):
        convert(self.run_dir, self.path)
        result = verify(self.run_dir, self.path)
        self.assertEqual(result, dict(frames=3, nodes=12, elements=3, max_abs_diff=0.0))
        root = zarr.open_group(self.path, mode="r")
        self.assertEqual(root["params"].attrs["mass"], 6.5)
        self.assertEqual(root["fields/displacement"].chunks, (1, 12, 3))
        np.testing.assert_array_equal(root["mesh/shells"][:], np.arange(12).reshape(3, 4))
        np.testing.assert_array_equal(root["mesh/node_part"][:], np.repeat([1, 3, 2], 4))
        np.testing.assert_array_equal(root["connectors/pairs"][:], [[1, 6]])
        np.testing.assert_array_equal(root["fields/displacement"][1, :, 2], -np.arange(1, 13))
        np.testing.assert_allclose(root["fields/plastic_strain"][2], [0.1, 0.2, 0])
        np.testing.assert_allclose(root["fields/von_mises"][2], [2, np.sqrt(3), 0])
        np.testing.assert_array_equal(root["history/impactor_velocity"][:], [-4, -2, 0])

    def test_native_energy_failure_only_removes_late_samples(self):
        self.meta["params"].update(end_time=1.0, mass=1, velocity=4)
        self.meta["animation_ms"] = .5
        (self.run_dir / "example.json").write_text(json.dumps(self.meta))
        for i in range(3):
            (self.run_dir / f"exampleA{i+1:03d}.vtk").write_text(animation(i * 10))
        engine = self.run_dir / "example_0001.out"
        engine.write_text("0 0 .001 SHELL 1 0%\n100 .8 .001 SHELL 1 9%\nNORMAL TERMINATION\n")
        # Zero at .20 ms, cutoff at .70. Valid part momentum takes priority
        # over a second node that does not reverse.
        native = "time,impactor MASS,impactor ZMOM,node 4 VZ,INTERNAL ENERGY,KINETIC ENERGY," \
                 "ROTATION ENERGY,EXTERNAL WORK,HOURGLASS ENERGY,TIME STEP,\n"
        history = "time_ms,impactor_force_z_kN,impactor_velocity_z_m_s,internal_J,kinetic_J,hourglass_J\n"
        for i in range(21):
            vz = min(i - 4, 1)
            ke = .5 * vz**2
            native += f"{i/20},1,{vz},-4,{8-ke},{ke},0,0,0,.001\n"
            history += f"{i/20},0,{vz},{8-ke},{ke},0\n"
        (self.run_dir / "exampleT01.csv").write_text(native)
        (self.run_dir / "history.csv").write_text(history)
        convert(self.run_dir, self.path, tags="contact_study")
        self.assertEqual(verify(self.run_dir, self.path)["frames"], 2)
        root = zarr.open_group(self.path, mode="r+")
        self.assertEqual(root.attrs["tags"], "contact_study truncated_at_stop")
        self.assertAlmostEqual(root.attrs["qc"]["qc_window_end"], .7)
        self.assertEqual(root["params"].attrs["end_time"], 1)
        np.testing.assert_array_equal(root["time"][:], [0, .5])
        np.testing.assert_allclose(root["history/time"][:], np.arange(15) / 20)
        self.assertEqual(root["history/impactor_velocity"].shape, (15,))
        self.assertEqual(root["fields/displacement"].shape, (2, 12, 3))
        root.attrs["qc"] = dict(root.attrs["qc"], qc_window_end=.69)
        with self.assertRaisesRegex(ValueError, "QC window"):
            verify(self.run_dir, self.path)
        engine.write_text(engine.read_text().replace("9%", "4%"))
        clean = self.run_dir / "clean.zarr"
        convert(self.run_dir, clean)
        self.assertEqual(verify(self.run_dir, clean)["frames"], 3)
        root = zarr.open_group(clean, mode="r")
        self.assertEqual(root.attrs["tags"], "")
        self.assertEqual(root["history/time"].shape, (21,))
        engine.write_text(engine.read_text().replace(".8 .001 SHELL 1 4%", ".7 .001 SHELL 1 5%"))
        with self.assertRaisesRegex(ValueError, "Failed QC"):
            convert(self.run_dir, self.run_dir / "bad.zarr")

    def test_e02_ke_endpoint_keeps_first_subthreshold_history_sample(self):
        self.meta.update(example="E02_round_tube_oblique", impactor_node=9, history_ms=.025)
        self.meta["params"].update(angle=15, mass=1, velocity=4)
        (self.run_dir / "example.json").write_text(json.dumps(self.meta))
        (self.run_dir / "example_0001.out").write_text(
            "0 0 .001 SHELL 1 0%\n100 .1 .001 SHELL 1 1%\nNORMAL TERMINATION\n")
        native = ("time,impactor MASS,impactor ZMOM,DATABASE_HISTORY_NODE 9 DZ,"
                  "INTERNAL ENERGY,KINETIC ENERGY,ROTATION ENERGY,EXTERNAL WORK,"
                  "HOURGLASS ENERGY,TIME STEP,\n")
        history = "time_ms,impactor_force_z_kN,impactor_velocity_z_m_s,internal_J,kinetic_J,hourglass_J\n"
        for i, vz in enumerate([-4, -2, -.4, -.35, -.3]):
            native += f"{i/40},1,{vz},{-i},{i},{8-i},0,0,0,.001\n"
            history += f"{i/40},0,{vz},{i},{8-i},0\n"
        (self.run_dir / "exampleT01.csv").write_text(native)
        (self.run_dir / "history.csv").write_text(history)
        convert(self.run_dir, self.path)
        self.assertEqual(verify(self.run_dir, self.path)["frames"], 2)
        root = zarr.open_group(self.path, mode="r+")
        self.assertEqual(root.attrs["tags"], "wall_ke_stop")
        self.assertAlmostEqual(root.attrs["qc"]["t_ke_1pct"], .075)
        np.testing.assert_allclose(root["time"][:], [0, .05])
        np.testing.assert_allclose(root["history/impactor_velocity"][:], [-4, -2, -.4, -.35])
        root.attrs["qc"] = dict(root.attrs["qc"], t_ke_1pct=.05)
        with self.assertRaisesRegex(ValueError, "QC window"):
            verify(self.run_dir, self.path)

    def test_corrupt_arrays_are_rejected(self):
        self.meta["connectors"] = []
        (self.run_dir / "example.json").write_text(json.dumps(self.meta), encoding="utf-8")
        convert(self.run_dir, self.path)
        root = zarr.open_group(self.path, mode="r+")
        self.assertEqual(root["connectors/pairs"].shape, (0, 2))
        for key, index, value in [
            ("time", 1, 0), ("history/time", 1, 0), ("mesh/thickness", 1, np.inf),
            ("fields/displacement", (1, 2, 0), 1), ("fields/plastic_strain", (2, 1), np.nan),
            ("fields/von_mises", (0, 0), 0.1),
        ]:
            with self.subTest(key=key):
                old = root[key][index]
                root[key][index] = value
                with self.assertRaises(ValueError):
                    verify(self.run_dir, self.path)
                root[key][index] = old
        del root["mesh/coords"]
        root.create_array("mesh/coords", data=np.zeros((11, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "shape"):
            verify(self.run_dir, self.path)

    def test_missing_frame_and_deleted_shell(self):
        frame = self.run_dir / "exampleA002.vtk"
        frame.unlink()
        with self.assertRaisesRegex(ValueError, "missing VTK"):
            convert(self.run_dir, self.path)
        frame.write_text(animation(1).replace("\n0 1 1 0\n", "\n0 0 1 0\n"), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "Inactive"):
            convert(self.run_dir, self.path)
