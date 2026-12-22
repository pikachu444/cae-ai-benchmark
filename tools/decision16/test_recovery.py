"""Read-only tests of the physical 16+14 split and conservative admission on failed B."""

import unittest
from unittest.mock import patch
from gate16 import pilot_jobs, read_scores, SEARCH, PILOT, NEMO, R, RATES
from decide import REST, first_waves, decision
from context import rd, sha


class ClosedRun(unittest.TestCase):
    def test_complete_and_missing_specs(self):
        proof = rd(R / SEARCH / "verified.json")
        self.assertTrue(proof["partial"])
        self.assertFalse(proof["complete"])
        sub = rd(R / REST / "run.json")["config"]["plan"]
        original = rd(R / SEARCH / "run.json")["config"]["plan"]
        self.assertEqual(sub["zip_sha256"], original["zip_sha256"])
        self.assertEqual(sub["continuation_of"], sha(R / SEARCH / "verified.json"))
        self.assertEqual(sub["data"], original["data"])
        rebuild = lambda s: (s["model"], float(s["rate"]), s["ex"], int(s["updates"]))
        seen = [rebuild(r) for wave in [PILOT, SEARCH] for r in read_scores(wave)]
        new = [rebuild(s) for slot in sub["slots"] for s in slot]
        self.assertEqual((len(seen), len(new)), (31, 14))
        self.assertFalse(set(seen) & set(new))
        self.assertEqual(
            set(seen + new),
            {rebuild(s) for s in pilot_jobs(NEMO) + pilot_jobs(NEMO, True)},
        )
        self.assertEqual(len(set(seen + new)), 45)

    def test_no_selection_if_14_outstanding(self):
        if (R / REST / "verified.json").exists():
            self.assertEqual(first_waves(), [PILOT, SEARCH, REST])
        else:
            with self.assertRaises(FileNotFoundError):
                first_waves()

    def test_deferred_a_cannot_admit(self):
        geo = "geotransolver"
        rate = RATES[geo]
        grid = {geo: {rate: {"E03": 15, "E07": 40, "E10": 30}}}
        fake = ({geo: rate}, grid, {})
        with patch("decide.candidates", return_value=fake):
            out = decision([geo])[geo]
            self.assertFalse(out["passed"] or out["b"])
            self.assertIsNone(out["a"])
            grid[geo][rate]["E10"] = 19
            with self.assertRaises(AssertionError):
                decision([geo])


if __name__ == "__main__":
    unittest.main()
