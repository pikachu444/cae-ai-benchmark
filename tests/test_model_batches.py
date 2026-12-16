"""Check heterogeneous and shared-geometry batches against independent CPU queries."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import torch

from crashbench.data import CrashDataset, FIELDS, FieldStats
from crashbench.train.common import build_model, initial_state, load_config, weighted_mse
from tests.fixtures import fixture_index


class ModelBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = CrashDataset(fixture_index())
        val = CrashDataset(fixture_index(), "val")
        cls.stats = FieldStats.fit(train)
        cls.samples, cls.states, cls.dt = [], [], []
        # Deliberately interleave mesh sizes and vary the AR seed and step length.
        for data, j in ((train, 1), (val, 2), (train, 4)):
            sample = data.sample(0, j)
            seed = data.sample(0, j - 1)
            state = initial_state(seed, cls.stats)
            if j > 1:
                before = data.sample(0, j - 2)
                prev = cls.stats.normalize(before.targets)["displacement"]
                state["velocity"] = (state["displacement"] - prev) / (seed.time - before.time)
            cls.samples.append(sample)
            cls.states.append(state)
            cls.dt.append(sample.time - seed.time)

    @unittest.skipUnless(find_spec("torch_geometric"), "optional PyG")
    def test_graph_cache_reuses_geometry_and_disjoint_routing(self):
        from crashbench.models.baselines import surrogates

        cache = surrogates._GraphCache()
        first, other = (s.mesh for s in self.samples[:2])
        sizes = [len(first.coords), len(other.coords)]
        e, a = surrogates._edges(other)
        with patch.object(surrogates, "_edges", wraps=surrogates._edges) as build:
            g, attr, shells = cache.pack([first, other], sizes)
            repeat = cache.pack([first.to("cpu"), other], sizes)
            self.assertIs(repeat[0], g)
            self.assertIs(repeat[1], attr)
            self.assertIs(repeat[2], shells)
            self.assertEqual(build.call_count, 2)
            torch.testing.assert_close(g.edge_index[:, -e.size(1):], e + sizes[0])
            torch.testing.assert_close(attr[-len(a):], a)
            src, dst = g.edge_index
            torch.testing.assert_close(g.batch[src], g.batch[dst])
            cache.pack([other, first], sizes[::-1])
            self.assertEqual(build.call_count, 2)
            with torch.inference_mode():
                self.assertTrue(cache.pack([first], sizes[:1])[1].is_inference())
            self.assertFalse(cache.pack([first], sizes[:1])[1].is_inference())

    def test_crashtral(self):
        for name in ("crashtral_s", "crashtral_m"):
            with self.subTest(model=name):
                self.check_batches(name)

    @unittest.skipUnless(find_spec("physicsnemo"), "optional PhysicsNeMo")
    def test_physicsnemo(self):
        for name in ("meshgraphnet", "meshgraphnet_ar", "transolver", "geotransolver", "figconvunet"):
            with self.subTest(model=name):
                self.check_batches(name)

    @torch.no_grad()
    def check_batches(self, name):
        torch.random.default_generator.manual_seed(17)
        cfg = load_config("configs/train/specialist.yaml", name)
        if name.startswith("crashtral_"):
            # 120 vs 130 shells per sheet produces different token counts.
            cfg["model_args"]["patch_size"] = 40
        model = build_model(cfg, self.stats).eval()
        ar = name == "meshgraphnet_ar"
        expected = []
        for i, sample in enumerate(self.samples):
            kwargs = dict(previous=self.states[i], dt=self.dt[i]) if ar else {}
            expected.append(model(sample.mesh, sample.params, sample.time, **kwargs))
        targets = [self.stats.normalize(sample.targets) for sample in self.samples]
        self.assertIs(self.samples[0].mesh, self.samples[2].mesh)
        for indices in ((0, 2), (0, 1, 2)):
            with self.subTest(indices=indices):
                samples = [self.samples[i] for i in indices]
                kwargs = {}
                if ar:
                    kwargs = dict(previous=[self.states[i] for i in indices],
                                  dt=torch.stack([self.dt[i] for i in indices]))
                actual = model([s.mesh for s in samples], torch.stack([s.params for s in samples]),
                               torch.stack([s.time for s in samples]), **kwargs)
                losses, reference = [], []
                for out, i in zip(actual, indices, strict=True):
                    self.assertEqual(set(out), set(FIELDS))
                    for k in FIELDS:
                        torch.testing.assert_close(out[k], expected[i][k], rtol=1e-4, atol=5e-5)
                    losses.append(weighted_mse(out, targets[i], cfg["weights"]))
                    reference.append(weighted_mse(expected[i], targets[i], cfg["weights"]))
                torch.testing.assert_close(torch.stack(losses).mean(), torch.stack(reference).mean(),
                                           rtol=2e-5, atol=1e-5)
