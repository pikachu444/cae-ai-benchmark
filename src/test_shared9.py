"""No accelerator or Kaggle call. Simulate two blocked workers, lease expiry and operator STOP."""

import json, unittest, tempfile, time
from pathlib import Path
from heartbeat9 import Heartbeat, permission
from control7 import Control
from context import V, record, dump, rd, now
from lease8 import lease
import secrets


class HeartbeatTests(unittest.TestCase):
    def test_expired(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            dump(
                d / "flag.json",
                dict(state="RUN", run_id="id", expires_unix=time.time() - 2),
            )
            with self.assertRaises(TimeoutError):
                permission(d, "id", 0)
            with self.assertRaises(InterruptedError):
                permission(d, "wrong", 0)
            (d / "STOP").touch()
            with self.assertRaises(InterruptedError):
                permission(d, "id", 0)

    def test_stop_never_renew(self):
        with tempfile.TemporaryDirectory() as t:
            h = Heartbeat(("https://example.invalid/", "unit"), Path(t), "id")
            h.last = dict(state="STOP", run_id="id")
            with self.assertRaises(ValueError):
                h.publish()
            self.assertFalse((Path(t) / "flag.json").exists())


if __name__ == "__main__":
    folder = V / "out/review9" / ("handshake_" + secrets.token_hex(4))
    record(folder, dict(guard="single", limits=[3, 12, 180]))
    c = Control(
        folder, secrets.token_hex(14), "local", rd(folder / "run.json")["config_sha256"]
    )
    with lease(folder, c.run_id, 70) as auth:
        c.reader = h = Heartbeat(auth, folder, c.run_id)
        for i in range(3):
            for gpu in range(2):
                dump(folder / ("tick%d.json" % gpu), [gpu, i * 10])
            assert c.allow(0, force=True)
            h.publish()
            assert permission(folder, c.run_id)["state"] == "RUN"
        (folder / "STOP").touch()
        # Exercise the remotely issued signal, using a distinct requester working directory.
        child = folder / "client"
        child.mkdir()
        h.folder = child
        assert not c.reader()["state"] == "RUN"
        with unittest.TestCase().assertRaises(ValueError):
            h.publish()
    assert rd(folder / "closed.json")["restored"]
    assert any(
        json.loads(l)["progress"] == [[0, 0, 20], [1, 1, 20]]
        for l in (folder / "reads.jsonl").read_text().splitlines()
    )
    print("shared control verified", folder.name)
