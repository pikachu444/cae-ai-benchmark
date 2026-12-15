from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from crashbench.cli import main
from crashbench.models.registry import register_model
from crashbench.sims.qc import gate_failures


class CommandTests(unittest.TestCase):
    def test_generate_then_fail_closed_without_output(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(['sim', 'generate', '--config', 'configs/sim/e01.yaml', '--out', folder]), 0)
            self.assertTrue((Path(folder) / 'E01_mid.k').exists())
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['sim', 'qc', folder]), 1)
            self.assertFalse(json.loads(output.getvalue())['passed'])

    def test_duplicate_model_and_exact_qc_thresholds(self):
        with self.assertRaises(ValueError):
            register_model('crashtral_s')(lambda: None)
        self.assertEqual(len(gate_failures(dict(hg_ratio=.1, energy_error=.05, dt_drop=10))), 3)
