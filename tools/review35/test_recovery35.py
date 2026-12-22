import unittest, tempfile
from pathlib import Path
from resume35 import completion, validate_proof, archive, sha, persist


class TestSealed(unittest.TestCase):
    def setUp(self):
        self.data = dict(at=17, finished={str(k): "hash" for k in range(40)}, scored=0)

    def test_time(self):
        r = completion(self.data, "release", "later")
        self.assertEqual(
            (r["progress_at"], r["recorded_at"], self.data["at"]), (17, "later", 17)
        )

    def test_live_clock_and_progress_clock_are_independent(self):
        from release28 import remote_receipt

        reply = dict(
            progress=self.data, live=dict(stage="sealed", completed=40, scored=0, at=18)
        )
        out = remote_receipt(reply, "hash", "2026-12-22T20:02:55+00:00")
        self.assertEqual((out["progress_at"], out["sealed_at"]), (17, 18))
        self.assertEqual(out["at"], out["recorded_at"])
        for override in [
            dict(at=16),
            dict(completed=39),
            dict(stage="running"),
            dict(scored=1),
        ]:
            with self.assertRaises(AssertionError):
                remote_receipt(
                    dict(reply, live=dict(reply["live"], **override)), "hash", "later"
                )

    def test_lock_excludes_second_controller(self):
        from guard34 import mutex

        with tempfile.TemporaryDirectory() as path:
            lock = Path(path) / "owner"
            with mutex(lock):
                with self.assertRaises(BlockingIOError):
                    with mutex(lock):
                        self.fail("duplicate lock")
            with mutex(lock):
                self.assertTrue(lock.exists())

    def test_incomplete(self):
        for opts in (dict(scored=1), dict(finished={})):
            with self.assertRaises(AssertionError):
                completion(dict(self.data, **opts), "release", "later")

    def test_gate(self):
        p = dict(
            stage="sealed",
            checks=dict(outputs=120, normal=40, volume=40, timestep=40, energy=40),
            progress=self.data,
            release_sha="h",
            live_at=18,
            progress_sha="p",
            live_sha="l",
        )
        self.assertEqual(validate_proof(p, "h")["sealed_at"], 18)
        for opts in (
            dict(release_sha="x"),
            dict(stage="held"),
            dict(checks=dict(p["checks"], energy=39)),
        ):
            with self.assertRaises(AssertionError):
                validate_proof(dict(p, **opts), "h")

    def test_idempotent(self):
        with tempfile.TemporaryDirectory() as path:
            home = Path(path)
            item = home / "issue.json"
            persist(item, {"a": 1})
            marks = {item: sha(item)}
            for _ in range(2):
                archive(home / "archive", marks)
                persist(home / "complete.json", {"a": 2})
            self.assertEqual(sha(home / "archive" / item.name), marks[item])
            with self.assertRaises(AssertionError):
                persist(home / "complete.json", {"a": 3})


class WindowsBoot(unittest.TestCase):
    def test_clock_jitter(self):
        from continuous26 import same_boot

        self.assertTrue(same_boot(1797465530.3258567, 1797465530.325881))
        self.assertFalse(same_boot(None, 1797465530.325881))
        self.assertFalse(same_boot(123.0, 124.0))
