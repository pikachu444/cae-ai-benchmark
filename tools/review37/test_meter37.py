from pathlib import Path
import unittest
import tempfile
from meter37 import complete,REMOTE_CODE

class Meter(unittest.TestCase):
    def test_telemetry_only(self):
        self.assertIn("--query-gpu=",REMOTE_CODE)
        self.assertIn("time.sleep",REMOTE_CODE)
        self.assertNotIn("powercfg",REMOTE_CODE)
        self.assertNotIn("SetThreadExecutionState",REMOTE_CODE)

    def test_end(self):
        with tempfile.TemporaryDirectory() as base:
            path=Path(base)
            self.assertFalse(complete(path))
            (path/"closure.json").write_text("{}")
            (path/"forecast.json").write_text('{"tasks":[]}')
            self.assertTrue(complete(path))
