import unittest
from method29 import active


class SignedInput(unittest.TestCase):
    def setUp(self):
        self.job = dict(
            id="run",
            track="p1_dynamic",
            model="m",
            ex="E03",
            role="main",
            updates=8000,
            batch=1,
            seed=41,
        )
        self.p = dict(
            ex="E03",
            train_ids=["a"],
            train_digest="training",
            mask=[True] * 27,
            center=[1] * 27,
            scale=[2] * 27,
        )
        self.book = dict(
            jobs={"run": self.job},
            scaled=["run"],
            decisions=dict(m="adopt"),
            profiles=dict(E03=self.p),
        )
        self.meta = dict(train=["a"], val=["b"], files={"E03.pt": "training"})

    def test_only_adopted(self):
        self.assertEqual(active(self.job, self.book, self.meta), self.p)
        self.book["decisions"]["m"] = "retain"
        with self.assertRaises(AssertionError):
            active(self.job, self.book, self.meta)
        self.book["scaled"] = []
        self.assertIsNone(active(self.job, self.book, self.meta))

    def test_identity(self):
        for m in [
            dict(self.meta, train=["x"]),
            dict(self.meta, val=["a"]),
            dict(self.meta, files={"E03.pt": "old"}),
        ]:
            with self.assertRaises(AssertionError):
                active(self.job, self.book, m)
        with self.assertRaises(AssertionError):
            active(dict(self.job, rate=0.1), self.book, self.meta)

    def test_existing_static_transform_once(self):
        self.job.update(track="p2_phone", ex="09")
        with self.assertRaises(AssertionError):
            active(self.job, self.book, {})
        self.book["scaled"] = []
        self.assertIsNone(active(self.job, self.book, {}))
