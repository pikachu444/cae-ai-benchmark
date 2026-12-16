"""Exercise static specialists through the same packed training and scoring paths as shells."""
import csv
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import torch

from crashbench.cli import main
from crashbench.config import load_config
from crashbench.data import CrashDataset, FieldStats
from crashbench.eval.evaluate import evaluate_checkpoint
from crashbench.models.baselines.surrogates import _edges
from crashbench.models.registry import build_model
from crashbench.train.batching import Batch, Queries, training_loss
from crashbench.train.trainer import train
from tests.fixtures.static import static_root


PROFILE = "configs/train/kaggle_static.yaml"


class StaticTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        cls.addClassCleanup(tmp.cleanup)
        cls.root = static_root(Path(tmp.name))
        cls.data = CrashDataset(cls.root, examples=["E8"])
        cls.stats = FieldStats.fit(cls.data)

    def test_c3d10_sides_follow_calculix_midside_order(self):
        mesh = self.data[0].mesh
        single = replace(mesh, tets=mesh.tets[:1])
        paths = [(0, 4, 1), (1, 5, 2), (2, 6, 0), (0, 7, 3), (1, 8, 3), (2, 9, 3)]
        nodes = single.tets[0].tolist()
        expected = {(nodes[i], nodes[j]) for a, m, b in paths for i, j in ((a, m), (m, b), (m, a), (b, m))}
        edges, attr = _edges(single)
        self.assertEqual(set(map(tuple, edges.T.tolist())), expected)
        self.assertEqual(attr.shape, (24, 5))
        self.assertFalse(attr[:, 4].any())
        richer, _ = _edges(single, face_diagonals=True)
        self.assertEqual(richer.shape, (2, 48))
        for i, j in set(map(tuple, richer.T.tolist())) - expected:
            self.assertTrue(i in nodes[4:] and j in nodes[4:])
        edges, attr = _edges(mesh)
        self.assertEqual(len(set(map(tuple, edges.T.tolist()))), edges.shape[1])
        self.assertEqual(edges.unique().numel(), len(mesh.coords))
        torch.testing.assert_close(attr[:, :3], (mesh.coords[edges[1]] - mesh.coords[edges[0]]) / 4)
        torch.testing.assert_close(attr[:, 3], attr[:, :3].norm(dim=1))

    def test_checkpoint_roundtrip_and_train_only_statistics(self):
        cfg = load_config(PROFILE)
        cfg.update(data_root=str(self.root), max_steps=1, batch_size=2)
        result = train(cfg, root=self.root / "runs")
        self.assertEqual((result["train_runs"], result["val_runs"], result["test_runs"]), (9, 1, 2))
        directory = self.root / "runs" / cfg["name"]
        report = evaluate_checkpoint(directory, data_root=self.root)
        self.assertEqual(report["overall"]["qoi_mae"], result["test_qoi_mae"])
        self.assertEqual(report["overall"]["relative_l2_displacement"], result["test_relative_l2_displacement"])
        self.assertEqual(len(report["per_run"]), 2)
        manifest = json.loads((directory / "run.json").read_text())
        self.assertEqual(manifest["samples_per_epoch"], 9)
        self.assertEqual(manifest["qoi_unit"], "um")
        saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(saved["stats"]["param_mean"], self.stats.param_mean)
        self.assertEqual(saved["stats"]["param_names"], self.stats.param_names)
        sample = self.data[0]
        with self.assertRaisesRegex(ValueError, "parameter names"):
            self.stats.normalize_params(replace(sample, mesh=replace(sample.mesh, param_names=("wrong",))))

    def test_skip_ar_before_loading_data_or_calibrating(self):
        with self.assertLogs(level="WARNING") as log:
            output = train(load_config(PROFILE, "meshgraphnet_ar"))
            self.assertEqual(output["status"], "skipped")
            main(["sweep", "specialist", "--config", PROFILE, "--models", "meshgraphnet_ar",
                  "--output-dir", str(self.root)])
        self.assertIn("only one frame", " ".join(log.output))
        with (self.root / "sweep_status.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(r["example"], r["status"]) for r in rows], [("E8", "skipped"), ("E9", "skipped")])

    def test_packed_models_ignore_time_and_unused_field_weights(self):
        names = ["crashtral_s", "crashtral_m"]
        if find_spec("physicsnemo"):
            names.extend(["meshgraphnet", "transolver", "geotransolver", "figconvunet"])
        for name in names:
            with self.subTest(model=name):
                self.check_model(name)

    def check_model(self, name):
        cfg = load_config(PROFILE, name)
        self.assertEqual(cfg["weights"], {"displacement": 1.0})
        cfg["weights"].update(von_mises=10, plastic_strain=50)
        queries = Queries(self.data, cfg)
        batch = Batch([queries[0, 0], queries[1, 0]])
        model = build_model(cfg, self.stats)
        loss = training_loss(model, batch, self.stats, cfg)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
        model.eval()
        with torch.no_grad():
            sample = self.data[0]
            params = self.stats.normalize_params(sample)
            a = model(sample.mesh, params, sample.time)
            self.assertEqual(set(a), {"displacement"})
            self.assertEqual(a["displacement"].shape, sample.mesh.coords.shape)
            torch.testing.assert_close(a, model(sample.mesh, params, sample.time + 9), atol=0, rtol=0)
            changed = model(sample.mesh, params + 1, sample.time)
            self.assertFalse(torch.equal(a["displacement"], changed["displacement"]))
