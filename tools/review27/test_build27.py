from unittest import TestCase
from setup27 import worker, adapter, shell, verify, sequence, cases


class Build(TestCase):
    def test_all_sources_compile(self):
        for f in (worker, adapter, shell, verify):
            compile(f(), f.__name__, "exec")

    def test_budget(self):
        self.assertIn("trial.samples == 800", worker())
        self.assertIn("len(trace) == 4", worker())
        self.assertIn('len(r["trace"]) == 4', verify())
        self.assertNotIn("8000", verify() + worker())
        self.assertIn("from memory25", worker())

    def test_single_change(self):
        self.assertIn('elif arm == "radii"', adapter())
        self.assertIn('if arm == "global_z"', adapter())
        self.assertIn("==signature(trial.model)", adapter())

    def test_permutation(self):
        for ex in ("E03", "E10"):
            m = cases(ex)
            self.assertEqual(sequence(41, m, ex), sequence(41, m, ex))
            self.assertNotEqual(sequence(41, m, ex), sequence(42, m, ex))

    def test_seed_scope(self):
        self.assertIn('torch.manual_seed(spec["seed"])', shell())
        self.assertIn('random.Random(spec["seed"])', shell())
        self.assertIn('spec["seed"] not in (41,42)', shell())
