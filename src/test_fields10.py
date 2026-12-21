"""Unit checks. No external queries, data audit on manufactured arrays only."""

import unittest
import numpy as np
import torch
from packsolid10 import collapse, ORDER
from solid10 import lift, adj, solid_config
from crashtral.armadillo.fields import Norm
from crashtral.armadillo.objective import losses
from crashtral.armadillo.adapter import conditioning
from crashbench.data.schema import Mesh, Sample
from crashtral.armadillo.config import load
from crashtral.armadillo.adapter import prepare, deformable_route


class Fields10(unittest.TestCase):
    def test_lift(self):
        m = np.array([[8, 3, 4, 7, 6, 9, 2, 1, 5, 0]])
        node, conn, ref, pairs = collapse(m, 10)
        u = torch.tensor(
            [[0.0, 1.0, 2.0], [1.0, 0.0, 2.0], [1.0, 1.0, 2.0], [0.0, 0.0, 2.0]]
        )
        all_nodes = lift(u, ref)
        torch.testing.assert_close(all_nodes[node], u)
        torch.testing.assert_close(all_nodes[m[0, 4:]], u[conn[0][ORDER]].mean(1))
        edge = adj(pairs, len(node))
        self.assertEqual(len(set(map(tuple, edge.T.tolist()))), 16)

    def test_orphan_and_inconsistent_edge(self):
        m = np.arange(10).reshape(1, -1)
        with self.assertRaises(ValueError):
            collapse(m, 11)
        other = m.copy()
        other[0, 4:6] = [5, 4]
        with self.assertRaises(ValueError):
            collapse(np.vstack([m, other]), 10)

    def test_physical_design(self):
        cfg = solid_config("lite-5M", ["E_sub", "CTE"])
        a = Sample(None, torch.tensor([1.0, 2.0]), torch.tensor(0.0), {})
        torch.testing.assert_close(conditioning(a, cfg)[:2], a.params)
        cfg["conditioning"].append("pressure")
        with self.assertRaises(ValueError):
            conditioning(a, cfg)

    def test_missing_stress_never_zero_label(self):
        cfg = load()
        cfg["displacement_only"] = True
        coords = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        )
        m = Mesh(
            torch.cat([coords, coords + torch.tensor([0.0, 0.0, 2.0])]),
            torch.arange(8).view(2, 4),
            torch.tensor([1, 2]),
            torch.ones(2),
            torch.arange(1, 3).repeat_interleave(4),
            torch.tensor([1, 3]),
            torch.empty((0, 2), dtype=torch.long),
            torch.tensor([1, 2]),
            "validation",
        )
        path = deformable_route(m, prepare(m, cfg), cfg)
        stats = Norm(
            torch.zeros(1, 3), torch.ones(1), torch.empty(0), torch.empty(0), cfg
        )
        sample = Sample(
            m, torch.empty(0), torch.tensor(0.0), {"displacement": torch.ones(8, 3)}
        )
        results = dict(displacement=torch.ones(8, 3), residual=torch.zeros(8, 3))
        with self.assertRaises(ValueError):
            losses(sample, results, stats, path)
        cfg["loss"].update(von_mises=0.0, plastic_strain=0.0)
        total, terms = losses(sample, results, stats, path)
        self.assertLess(float(total), 1e-8)
        self.assertEqual(float(terms["von_mises"]), 0.0)
        self.assertEqual(set(stats.physical(results, sample.time)), {"displacement"})
        sample.targets["plastic_strain"] = torch.ones(2)
        with self.assertRaises(ValueError):
            losses(sample, results, stats, path)
