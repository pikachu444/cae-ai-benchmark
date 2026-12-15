import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from crashbench.sims.solvers.abaqus import Abaqus
from crashbench.sims.solvers.lsdyna import LSDyna
from crashbench.sims.solvers.opencourant import OpenCourant


class AdapterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.deck = self.root / 'case.k'
        self.deck.touch()

    @patch.dict(os.environ, CRASH_MIN_FREE_GB='0.001')
    def test_native_stages_and_byte_preserving_conversion(self):
        commands = []

        def native(command, *, cwd, env, stdout, stderr, check):
            self.assertEqual(cwd, self.root)
            self.assertEqual(env['OMP_NUM_THREADS'], '2')
            self.assertTrue(check)
            tool = Path(command[0]).name
            commands.append(tool)
            if tool.startswith('starter'):
                self.assertEqual(command[1:], ['-i', 'case.k', '-np', '1', '-nt', '2'])
                (cwd / 'case_0001.rad').touch()
            elif tool.startswith('engine'):
                self.assertEqual(command[1:], ['-i', 'case_0001.rad', '-nt', '2'])
                for filename in ['caseT01', 'caseA001', 'case_0001.out']:
                    (cwd / filename).touch()
            elif tool.startswith('th_to_csv'):
                (cwd / 'caseT01.csv').touch()
            elif tool.startswith('anim_to_vtk'):
                stdout.write(bytes([35, 10, 128, 13, 10]))

        with (
            patch.dict(os.environ, CRASHBENCH_OPENCOURANT_ROOT=str(self.root)),
            patch('subprocess.run', side_effect=native),
        ):
            result = OpenCourant().run(self.deck, 2)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(len(commands), 4)
        self.assertEqual((self.root / 'caseA001.vtk').read_bytes(), bytes([35, 10, 128, 13, 10]))
        self.assertEqual(json.loads((self.root / 'timing.json').read_text())['vtk_files'], 1)
        self.assertIn(self.root / 'caseT01.csv', result.outputs)
        with self.assertRaisesRegex(ValueError, 'clean run'):
            OpenCourant(self.root).run(self.deck)

    @patch.dict(os.environ, CRASH_MIN_FREE_GB='0.001')
    def test_starter_failure_stops_pipeline(self):
        with patch('subprocess.run', side_effect=subprocess.CalledProcessError(7, 'starter')) as run:
            result = OpenCourant(self.root).run(self.deck)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result.returncode, 7)
        self.assertIn('starter', result.timing['error'])

    @patch.dict(os.environ, CRASHBENCH_LSDYNA='dyna', CRASHBENCH_ABAQUS='abq')
    def test_partial_adapters(self):
        for adapter, filename, command in [
            (LSDyna(), 'd3plot01', ['dyna', 'i=case.k', 'ncpu=2']),
            (Abaqus(), 'case.odb', ['abq', 'job=case', 'input=case.inp', 'cpus=2', 'interactive']),
        ]:
            deck = self.deck if isinstance(adapter, LSDyna) else self.deck.with_suffix('.inp')
            deck.touch()
            (self.root / filename).touch()
            with patch('subprocess.run', return_value=subprocess.CompletedProcess(command, 0)) as run:
                result = adapter.run(deck, 2)
            self.assertEqual(run.call_args.args[0], command)
            self.assertEqual(result.outputs, (self.root / filename,))
