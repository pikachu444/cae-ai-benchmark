"""Synthetic control messages only. No live SSH or remote job submission."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import continuous26 as c


class Monitor(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.mocks = {}
        for key in (
            "check_wave",
            "inspect",
            "snapshot",
            "verified_start",
            "files",
            "connection",
            "ensure_sent",
            "stop_needed",
            "submit",
        ):
            m = patch.object(c, key)
            self.mocks[key] = m.start()
            self.addCleanup(m.stop)
        self.mocks["stop_needed"].return_value = False
        self.mocks["check_wave"].return_value = {"mode": "measure", "claims": {"a": {}}}
        self.mocks["verified_start"].return_value = {"boot": 42}
        self.proc = self.mocks["submit"].return_value
        self.proc.poll.return_value = None
        for m in [
            patch.object(c, "WAVES", self.path),
            patch("continuous26.time.sleep"),
        ]:
            m.start()
            self.addCleanup(m.stop)
        self.state = dict(
            wave="x",
            known=True,
            boot=42,
            active=False,
            resumable=True,
            states={"a": {}},
            terminal=None,
        )
        self.active = dict(self.state, active=True)
        self.done = dict(self.state, terminal={"OK": True})

    def test_disconnect_resume_no_second_start(self):
        self.mocks["inspect"].side_effect = [
            self.state,
            self.active,
            subprocess.TimeoutExpired("dummy", 1),
            self.active,
            self.done,
        ]
        self.assertTrue(c.monitor("x")["OK"])
        self.assertEqual(self.mocks["submit"].call_count, 1)

    def test_connection_never_dispatches_blind(self):
        self.mocks["inspect"].side_effect = [
            subprocess.TimeoutExpired("dummy", 1),
            dict(self.state, known=False),
        ]
        self.assertRaises(RuntimeError, c.monitor, "x")
        self.mocks["submit"].assert_not_called()

    def test_previous_worker_alive(self):
        c.dump(self.path / "x.launch-0", {"boot": 42})
        self.mocks["inspect"].side_effect = [self.active, self.active, self.done]
        self.assertTrue(c.monitor("x")["OK"])
        self.mocks["submit"].assert_not_called()

    def test_boot_positive_confirmation(self):
        c.dump(self.path / "x.launch-0", {"boot": 10})
        current = dict(self.state, states={"a": {"job": {"run": "saved"}}})
        self.mocks["inspect"].side_effect = [current, current, self.active, self.done]
        self.assertTrue(c.monitor("x")["OK"])
        self.mocks["submit"].assert_called_once_with("x", 1, 42)

    def test_no_checkpoint(self):
        c.dump(self.path / "x.launch-0", {"boot": 10})
        st = dict(self.state, resumable=False)
        self.mocks["inspect"].side_effect = [st, st]
        self.assertRaises(RuntimeError, c.monitor, "x")
        self.mocks["submit"].assert_not_called()

    def test_unknown_delivery(self):
        c.dump(self.path / "x.launch-0", {"boot": 42})
        self.mocks["inspect"].side_effect = [self.state, self.state]
        self.assertRaises(RuntimeError, c.monitor, "x")
        self.mocks["submit"].assert_not_called()
