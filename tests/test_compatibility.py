"""Read-only integration checks against a sibling legacy checkout, when available."""
import csv
from importlib import import_module, util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from crashbench.config import load_config
from crashbench.data import CrashDataset, FieldStats
from crashbench.data.zarr_io import open_run
from crashbench.models.registry import MODELS, build_model
from crashbench.sims.registry import EXAMPLES
from crashbench.train.losses import initial_state
from tests.fixtures import fixture_index

LEGACY = Path(os.environ.get('CRASHBENCH_LEGACY', Path(__file__).resolve().parents[2] / 'crashtral-study'))
INDEX = LEGACY / 'data/index.csv'


def legacy_package(name: str, folder: Path):
    spec = util.spec_from_file_location(name, folder / '__init__.py')
    module = util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Compatibility(unittest.TestCase):
    @unittest.skipUnless((LEGACY / 'sims/generators').is_dir(), 'legacy generators absent')
    @patch.object(sys, 'dont_write_bytecode', True)
    def test_golden_decks_and_metadata(self):
        original = legacy_package('golden_generators', LEGACY / 'sims/generators')
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            for code, example in EXAMPLES.items():
                with self.subTest(example=code):
                    params = {'run_id': code + '_golden'}
                    expected = original.EXAMPLES[code].generate(params, Path(directory) / 'old')
                    actual = example.generate(params, Path(directory) / 'new')
                    self.assertEqual(expected.read_bytes(), actual.read_bytes())
                    self.assertEqual(expected.with_suffix('.json').read_bytes(), actual.with_suffix('.json').read_bytes())

    @unittest.skipUnless(INDEX.is_file(), 'legacy data absent')
    def test_index_and_stop_window(self):
        with INDEX.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(rows)
        for truncated in ('True', 'False'):
            row = next(item for item in rows if item['truncated_at_stop'] == truncated)
            data = CrashDataset(INDEX, row['split'], run_names=[row['example'] + '/' + row['run_id']])
            group = open_run(data.runs[0].path)
            sample = data.sample(0, -1)
            self.assertEqual(len(sample.mesh.coords), int(row['nodes']))
            self.assertEqual(len(sample.targets['von_mises']), int(row['elements']))
            self.assertEqual(float(sample.time), float(group['time'][-1]))
            if truncated == 'True':
                self.assertEqual(row['rule_version'], 'stop-v1')
                self.assertLessEqual(float(sample.time), float(row['qc_window_end']) + 1e-5)
                self.assertLessEqual(float(group['history/time'][-1]), float(row['qc_window_end']) + 1e-5)

    @unittest.skipUnless((LEGACY / 'models').is_dir(), 'legacy models absent')
    @patch.object(sys, 'dont_write_bytecode', True)
    @torch.no_grad()
    def test_checkpoint_and_forward_parity(self):
        data = CrashDataset(fixture_index())
        stats = FieldStats.fit(data)
        sample = data.sample(0, 1)
        previous = initial_state(data.sample(0, 0), stats)
        self.addCleanup(self.remove_legacy_modules)
        legacy_package('models', LEGACY / 'models')
        for name in MODELS:
            with self.subTest(model=name):
                cfg = load_config('configs/train/specialist.yaml', name)
                if name.startswith('crashtral_'):
                    old = import_module('models.crashtral_lite').CrashtralLite(**cfg['model_args'])
                    old.displacement_scale.copy_(stats.std['displacement'])
                elif util.find_spec('physicsnemo'):
                    old = import_module('models.baselines').build_baseline(name)
                else:
                    continue
                new = build_model(cfg, stats)
                self.assertEqual(sum(param.numel() for param in old.parameters()),
                                 sum(param.numel() for param in new.parameters()))
                new.load_state_dict(old.state_dict(), strict=True)
                args = (sample.mesh, sample.params, sample.time)
                options = dict(previous=previous, dt=sample.time) if name.endswith('_ar') else {}
                torch.testing.assert_close(new.eval()(*args, **options), old.eval()(*args, **options), rtol=0, atol=0)
                del old, new

    @staticmethod
    def remove_legacy_modules():
        for name in list(sys.modules):
            if name == 'models' or name.startswith('models.'):
                del sys.modules[name]
