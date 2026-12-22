from unittest import TestCase
from phone28 import inputs, configure, policy, factory, ROOT, BASE


class Blind(TestCase):
    def test_sealed_split(self):
        self.assertEqual(len(inputs()), 20)
        self.assertFalse(policy()["score"])

    def test_split_guard(self):
        with self.assertRaises(AssertionError):
            configure([dict(key="key", case="09", split="train")], "key_L4_H30")
        with self.assertRaises(AssertionError):
            configure(inputs(), "key_L2_H60")

    def test_frozen_mesh(self):
        a = inputs()
        p, q = factory(a)
        self.assertEqual(q.root, ROOT)
        self.assertEqual(p.base, BASE)
        for case in a:
            t = case["key"] + "_L4_H30"
            config = p.config(t)
            self.assertEqual(config[1:4], (4, 0.3, 2.8))
            self.assertEqual(config[-1].parent, ROOT)
