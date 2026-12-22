import unittest
from rules25 import NAME, room, validate, next_kernel, migrate, JOBS, ORDER, LEDGER, rd


class Limits(unittest.TestCase):
    def setUp(self):
        self.q = dict(allowed_s=108000, used_s=70069.424848, reserved_s=0)
        self.book = dict(jobs=dict(item=dict(stage="reserved", owner="k2")))

    def try_it(self, **kwargs):
        args = dict(
            ids=["item"],
            book=self.book,
            quota_now=self.q,
            plans={"k1": 8462},
            seconds=25868,
            actual_owner="k2",
            stage="submission",
        )
        return validate(**dict(args, **kwargs))

    def test_budget(self):
        self.assertEqual(room(self.q, {"k1": 8462}), 25868)
        self.assertTrue(self.try_it())
        self.assertRaises(ValueError, self.try_it, seconds=25869)

    def test_already_submitted(self):
        self.assertRaises(ValueError, self.try_it, plans={NAME: 400})

    def test_two_sessions(self):
        self.assertRaises(ValueError, self.try_it, plans={"x": 100, "y": 100})

    def test_recheck_at_start(self):
        self.assertTrue(self.try_it(stage="start", plans={NAME: 25868, "k1": 8462}))
        self.assertRaises(
            ValueError,
            self.try_it,
            stage="start",
            plans={NAME: 25868, "k1": 8462},
            quota_now=dict(self.q, used_s=70342),
        )

    def test_other_owner(self):
        self.book["jobs"]["item"]["owner"] = "pc"
        self.assertRaises(ValueError, self.try_it)
        self.assertRaises(ValueError, self.try_it, stage="start", plans={NAME: 25868})

    def test_no_duplicate(self):
        self.assertRaises(ValueError, self.try_it, ids=["item", "item"])

    def test_fallback_order(self):
        book = rd(LEDGER)
        for s in JOBS.values():
            r = book["jobs"][s["id"]]
            r.update(
                stage="fit",
                cost=dict(pause_s=0, wall_s=100, ratio=None, decision="fit"),
            )
        self.assertEqual(next_kernel(migrate(book, [])), [])
        r = book["jobs"][JOBS["figconvunet"]["id"]]
        r["stage"] = "next_kaggle"
        r["cost"].update(pause_s=30, decision="pause")
        q = migrate(book, [])
        self.assertEqual(
            [q["jobs"][key]["spec"]["ex"] for key in next_kernel(q)], list(ORDER)
        )

    def test_only_current(self):
        self.book["jobs"]["item"]["stage"] = "verified"
        self.assertRaises(ValueError, self.try_it)


if __name__ == "__main__":
    unittest.main()
