"""Exercise the launch boundary and sampled-output checks without running a solver."""

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from crashbench.sims import pilot
from crashbench.sims.history import check_joints, check_mapping, export_history


class TestPilot(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.deck = self.root / "sample.k"
        self.meta = {"params": {"velocity": 10, "mass": 2, "end_time": 0.15},
                     "animation_ms": 0.5, "history_ms": 0.05}

    @patch.dict(os.environ, CRASH_MIN_FREE_GB="3")
    def test_unstarted_cases_remain_retryable(self):
        with patch.object(pilot, "SIMS", self.root), patch.object(pilot, "launch") as launch, \
                patch.object(pilot.psutil, "virtual_memory") as ram:
            ram.return_value.available = 3 * 1024**3
            item = pilot.case(pilot.EXAMPLES["E01"], "mid")
            result = pilot.run(item)
            launch.assert_not_called()
            self.assertEqual(result["termination"], "not_run")
            self.assertNotIn("passed", result)
            ram.return_value.available += 1
            launch.return_value = {"blocked": "RAM check blocked launch"}
            self.assertEqual(pilot.run(item)["termination"], "not_run")
            launch.assert_called_once_with(item[0])
            self.assertFalse(pilot.case(pilot.EXAMPLES["E01"], "mid")[2])
            self.assertFalse(list(self.root.rglob("failed.csv")))

    def test_aborted_attempt_is_logged_and_preserved(self):
        with patch.object(pilot, "SIMS", self.root), patch.object(pilot, "launch") as launch, \
                patch.object(pilot.psutil, "virtual_memory") as ram:
            ram.return_value.available = 4 * 1024**3
            launch.return_value = {"error": "Starter failed"}
            module = pilot.EXAMPLES["E01"]
            result = pilot.run(pilot.case(module, "low"))
            self.assertFalse(result["passed"])
            log = next(self.root.rglob("failed.csv"))
            self.assertIn("Starter failed", log.read_text())
            self.assertTrue(pilot.case(module, "low")[2])
            deck, _, existing = pilot.case(module, "low", rerun=True)
            self.assertFalse(existing)
            self.assertFalse((deck.parent / "timing.json").exists())
            self.assertEqual(len(list(self.root.rglob("timing.json"))), 1)

    def test_impulse_sign_and_node_fallback(self):
        history = self.root / "sampleT01.csv"
        raw = (
            "time,impactor    MASS ,impactor   ZMOM ,node 1 VZ,INTERNAL ENERGY,"
            "KINETIC ENERGY,ROTATION ENERGY,HOURGLASS ENERGY,CONTACT ENERGY,\n"
            "0,2,-20,-10,0,100,0,0,0\n"
            "0.0502,2,-16,-8,36,64,0,0,0\n"
            "0.1001,2,2,1,99,1,0,0,0\n"
        )
        for name, text in (("part momentum", raw), ("node 1 VZ", raw.replace("MASS", "unknown"))):
            history.write_text(text)
            stats = export_history(self.deck, self.meta)
            self.assertEqual(stats["velocity_source"], name)
            self.assertAlmostEqual(stats["final_vz_m_s"], 1)
            with (self.root / "history.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            impulse = sum(float(b["impactor_force_z_kN"]) *
                          (float(b["time_ms"]) - float(a["time_ms"]))
                          for a, b in zip(rows, rows[1:]))
            self.assertAlmostEqual(impulse, 22)
        history.write_text(raw.replace("0.0502", "0.045"))
        with self.assertRaisesRegex(ValueError, "spacing"):
            export_history(self.deck, self.meta)

    def test_verify_resolved_cards_and_frame_clock(self):
        (self.root / "sample_0000.out").write_text(
            "/ANIM/DT\n/ANIM/ELEM\n/TFILE\n/TH/NODE\n/RBODY\n/INTER/TYPE25\n/MAT/LAW36\n"
            " NUMBER OF INTEGRATION POINTS. . . = 5\n SHELL FORMULATION FLAG. . .= 24\n")
        engine = self.root / "sample_0001.rad"
        engine.write_text("/ANIM/DT\n0 0.5\n/ANIM/ELEM/EPSP\n/TFILE/4\n0.05\n")
        vtk = self.root / "sampleA001.vtk"
        vtk.write_text("\n"*5 + "TIME 1 1 double\n0\n")
        check_mapping(self.deck, self.meta)
        starter_path = self.root / "sample_0000.out"
        clean = starter_path.read_text() + "DE-ACTIVATION OF INITIAL PENETRATIONS . . . 5\n"
        starter_path.write_text(clean + "WARNING IN INTERFACE\nINITIAL PENETRATION AT NODE 20\n")
        with self.assertRaisesRegex(ValueError, "penetration"):
            check_mapping(self.deck, self.meta)
        starter_path.write_text(clean)
        self.meta["params"].update(friction=0.2, wall_friction=0.0)
        with self.assertRaisesRegex(ValueError, "separate tube and wall"):
            check_mapping(self.deck, self.meta)
        with (self.root / "sample_0000.out").open("a") as starter:
            starter.write("CONTACT TYPES (1:S1/S1;2:S1/S2;3:N/S  . . . 1\nFRICTION FACTOR . . . 0.2\n"
                          "CONTACT TYPES (1:S1/S1;2:S1/S2;3:N/S  . . . 2\nFRICTION FACTOR . . . 0.0\n")
        check_mapping(self.deck, self.meta)
        vtk.write_text("\n"*5 + "TIME 1 1 double\n0.5\n")
        with self.assertRaisesRegex(ValueError, "animation time"):
            check_mapping(self.deck, self.meta)
        engine.write_text(engine.read_text().replace("0.05", "0.1"))
        with self.assertRaisesRegex(ValueError, "TFILE"):
            check_mapping(self.deck, self.meta)

    def test_weld_verification_requires_both_native_endpoints(self):
        welds = [{"id": 101, "nodes": [30, 50]}, {"id": 102, "nodes": [21, 40]}]
        def body(wid, a, b):
            return (f" RIGID BODY ID {wid} CONSTRAINEDNODALRIGIDBODY_{wid}\n"
                    f" NUMBER OF NODES      2\n SECONDARY NODES \n   {a}    {b}\n")
        first, second = body(101, 50, 30), body(102, 21, 40)
        self.assertEqual(check_joints((first + second) * 2, welds), 2)
        with self.assertRaisesRegex(ValueError, "Missing Starter welds"):
            check_joints(first * 2, welds)
        with self.assertRaisesRegex(ValueError, "nodes for weld 102"):
            check_joints(first + body(102, 21, 41), welds)

    def test_peak_compression_tag_survives_rebound(self):
        self.meta.update(example="E01_square_tube_axial", impactor_node=11)
        history = self.root / "sampleT01.csv"
        for travel, expected in ((94.76, False), (154.61, True)):
            history.write_text(
                "time,DATABASE_HISTORY_NODE 11 VZ,DATABASE_HISTORY_NODE 11 DZ,"
                "INTERNAL ENERGY,KINETIC ENERGY,ROTATION ENERGY,HOURGLASS ENERGY,CONTACT ENERGY,\n"
                "0,-10,0,0,100,0,0,0\n"
                f"0.05,0,-{travel},99,1,0,0,0\n"
                "0.1,1,-90,99,1,0,0,0\n")
            stats = export_history(self.deck, self.meta)
            self.assertEqual(stats["max_travel_mm"], travel)
            self.assertIs(stats["bottoming_out"], expected)
