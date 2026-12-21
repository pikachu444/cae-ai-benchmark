"""Synthetic reference and adaptation checks. No hold-out data or production runs."""

import unittest
from context import V
import torch
from nemo8.models import CrashReference, optimizers, recipe_schedulers
from nemo8.reference import (
    preset,
    mesh_edges,
    nodal,
    valid_dofs,
    statistics,
    standard,
    physical,
    loss,
    relative,
    wu_car,
    wu_relative,
    fig_pressure_drag,
    future_label,
    moments,
)
from nemo8.autoregressive import (
    contact_edges,
    MultiGraph,
    noisy_pair,
    targets,
    fit_statistics,
    rollout,
    derivative_loss,
)

torch.set_num_threads(1)


class Native(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.xyz = torch.rand(40, 3)
        self.cells = torch.arange(40).reshape(10, 4)
        self.edges = mesh_edges(self.cells, 40)
        self.inputs = dict(
            x=self.xyz,
            thickness=self.xyz[:, 0:1],
            edge_index=self.edges,
            edge_attr=relative(self.xyz, self.edges),
        )

    def network(self, name):
        model = CrashReference(name)
        y = model(**self.inputs)
        self.assertEqual(y.shape, (40, 25, 3))
        mse = loss(y, self.xyz[:, None, :].expand(-1, 25, -1))
        mse.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
        return model

    def test_01_direct_graph(self):
        self.assertEqual(self.edges.shape, (2, 120))
        self.assertEqual(int((self.edges[0] == self.edges[1]).sum()), 40)
        self.assertTrue(
            torch.equal(
                self.inputs["edge_attr"][:80, :3],
                self.xyz[self.edges[0, :80]] - self.xyz[self.edges[1, :80]],
            )
        )
        m = self.network("meshgraphnet")
        self.assertEqual(
            (m.net.processor.processor_size, next(m.net.node_encoder.parameters()).shape[0]), (15, 128)
        )
        opts = optimizers(m)
        self.assertEqual(recipe_schedulers(opts)[0].T_max, 10000)

    def test_02_trajectory_stats(self):
        a = torch.tensor([0.0, 1.0, 2.0])[:, None, None].expand(-1, 2, 3)
        b = torch.tensor([4.0, 6.0, 8.0])[:, None, None].expand(-1, 8, 3)
        records = [
            dict(positions=p, thickness=p[0, :, :1], edge_index=torch.tensor([[0], [1]])) for p in (a, b)
        ]
        stats = statistics(records, "train", 2)
        torch.testing.assert_close(stats["position"][0], torch.full((3,), 3.5))
        torch.testing.assert_close(physical(standard(b, stats["position"]), stats["position"]), b)
        self.assertAlmostEqual(float(stats["velocity"][0][0] * stats["position"][1][0]), 0.75, places=5)
        with self.assertRaises(ValueError):
            statistics(records, "test", 2)
        self.assertAlmostEqual(float(loss(torch.ones(4, 2, 3), torch.zeros(4, 2, 3))), 1.0)

    def test_03_deformable_dofs(self):
        mask = valid_dofs(torch.tensor([True, False]), torch.tensor([[True, False, False], [False] * 3]))
        pred = torch.tensor([[99.0, 1.0, 2.0], [9.0, 8.0, 7.0]])
        self.assertEqual(float(loss(pred, torch.zeros_like(pred), free=mask)), 2.5)
        self.assertEqual(
            nodal(torch.tensor([[0, 1], [1, 2]]), torch.tensor([2.0, 4.0]), 3).flatten().tolist(),
            [2.0, 3.0, 4.0],
        )

    def test_04_transolver(self):
        m = self.network("transolver")
        self.assertEqual(
            [m.recipe["kwargs"][k] for k in ("n_layers", "slice_num", "n_hidden")], [6, 128, 256]
        )
        self.assertEqual(preset("wu_car")["kwargs"]["mlp_ratio"], 2)
        target = torch.ones(4, 4)
        self.assertAlmostEqual(
            float(wu_car(0 * target, target, torch.tensor([True, False, False, False]))), 1.5
        )
        self.assertEqual(float(wu_relative(0 * target, target)), 4.0)

    def test_05_geo_multiscale(self):
        model = CrashReference("geotransolver")
        hooks = []
        from physicsnemo.nn import BQWarp

        def observe(mod, args, out):
            hooks.append((mod.radius, mod.neighbors_in_radius))
            for tensor in args:
                torch.testing.assert_close(tensor, self.xyz[None])

        for layer in model.modules():
            if isinstance(layer, BQWarp):
                layer.register_forward_hook(observe)
        out = model(self.xyz, frame=3)
        self.assertEqual(out.shape, (40, 3))
        out.square().mean().backward()
        self.assertEqual(set(hooks), {(0.05, 8), (0.25, 32)})
        self.assertGreaterEqual(len(hooks), 4)
        self.assertEqual(future_label(1, 50), 0.0)
        self.assertEqual(future_label(50, 50), 0.98)
        with self.assertRaises(ValueError):
            future_label(0, 50)

    def test_06_geo_bumper(self):
        m = CrashReference("geo_bumper")
        y = m(self.xyz, frame=4, global_features=torch.ones(3))
        self.assertEqual(y.shape, (40, 5))
        self.assertEqual([type(o).__name__ for o in optimizers(m)], ["Muon", "AdamW"])
        zeros = torch.zeros_like(y)
        zeros[:, 4] = 1.0
        self.assertAlmostEqual(float(loss(zeros, torch.zeros_like(y))), 0.2)
        with self.assertRaises(ValueError):
            m(self.xyz, frame=1)

    def test_07_fig_native(self):
        net = self.network("figconvunet")
        cfg = net.recipe["kwargs"]
        self.assertEqual([cfg[k] for k in ("knn_k", "pos_encode_dim", "num_levels")], [16, 16, 2])
        self.assertEqual(
            [x[1] for x in cfg["resolution_memory_format_pairs"]],
            [[2, 64, 64], [64, 2, 64], [64, 64, 2]],
        )
        self.assertEqual(
            fig_pressure_drag(torch.zeros(3), torch.zeros(1), torch.ones(3), torch.ones(1)).item(), 2
        )

    def test_08_fig_six_directions(self):
        from physicsnemo.models.figconvnet.geometries import GridFeatures, grid_init
        from physicsnemo.models.figconvnet.grid_feature_group import (
            GridFeatureGroup,
            GridFeaturesGroupIntraCommunication,
        )
        from l2_core import fix_fig_axes

        grids = [
            grid_init((5.0, 6.0, 7.0), (-1.0, -2.0, -3.0), shape)[None]
            for shape in ((2, 5, 6), (4, 2, 6), (4, 5, 2))
        ]
        raw = [v @ torch.tensor([[1.0], [10.0], [100.0]]) for v in grids]
        for i in range(3):
            group = GridFeatureGroup(
                [
                    GridFeatures(g, y if j == i else torch.zeros_like(y))
                    for j, (g, y) in enumerate(zip(grids, raw))
                ]
            )
            got = fix_fig_axes(GridFeaturesGroupIntraCommunication("sum"))(group)
            for j, item in enumerate(got):
                torch.testing.assert_close(item.features, raw[j], atol=0.0002, rtol=1e-5)

    def test_09_adapted_horizon(self):
        self.assertEqual(preset("transolver", 72)["kwargs"]["out_dim"], 216)
        self.assertEqual(preset("figconvunet", 28)["kwargs"]["out_channels"], 84)
        self.assertEqual(preset("meshgraphnet")["kwargs"]["output_dim"], 75)


class Moving(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        ref = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.02, 0, 0], [1.0, 0.02, 0]])
        nodes = torch.tensor([True, True, True, False])
        self.r = dict(
            previous=ref * 0.98,
            reference=ref,
            current=ref,
            future=ref * 1.03,
            structural=torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]),
            normal=nodes,
            free=nodes[:, None].repeat(1, 3),
            type=(~nodes).long(),
            prescribed=ref,
        )
        self.spec = preset("meshgraphnet_ar")

    def test_10_dynamic_edges(self):
        r = self.r
        edges = contact_edges(r["current"], r["structural"], 0.05)
        self.assertEqual(set(map(tuple, edges.T.tolist())), {(0, 2), (2, 0), (1, 3), (3, 1)})
        self.assertEqual(contact_edges(r["current"] * 10, r["structural"], 0.05).numel(), 0)
        self.assertEqual(contact_edges(r["current"], edges, 0.05).numel(), 0)

    def test_11_boundary_noise(self):
        r = self.r
        a, b = noisy_pair(r["current"], r["future"], r["free"], self.spec, torch.ones(4, 3))
        torch.testing.assert_close(b - r["future"], 0.9 * r["free"].float())
        y = targets(r["previous"], a, b)
        torch.testing.assert_close(
            y - targets(r["previous"], r["current"], r["future"]), -1.1 * r["free"].float()
        )
        self.assertEqual(float(derivative_loss(torch.ones_like(a), a * 0, r["normal"], r["free"])), 3.0)

    def test_12_ar_messages_and_rollout(self):
        r = self.r
        model = MultiGraph(kinematic=True)
        stats = fit_statistics([r], self.spec, "train")
        loss_ar = model.training_objective(r, stats, noise=torch.zeros_like(r["current"]))
        loss_ar.backward()
        self.assertEqual(len(model.blocks), 15)
        for stream in (model.mesh, model.world):
            self.assertTrue(stream[0].weight.grad.abs().max() > 0)
        prescribed = [r["current"], r["current"] + 1]
        seq = rollout(model, r, stats, torch.tensor([0.0, 2.0, 4.0]), prescribed)
        torch.testing.assert_close(seq[:, -1], torch.stack(prescribed)[:, -1])
        with self.assertRaises(ValueError):
            rollout(model, r, stats, torch.tensor([0.0, 0.5, 1.0]), prescribed)

    def test_13_plate(self):
        r = dict(self.r, vm=torch.arange(4).float())
        model = MultiGraph("pfaff_plate")
        stats = fit_statistics([r], model.recipe, "train")
        _, future = noisy_pair(r["current"], r["future"], r["free"], model.recipe)
        torch.testing.assert_close(future, r["future"])
        self.assertEqual(model(r, stats).shape, (4, 4))
        self.assertTrue(torch.isfinite(model.training_objective(r, stats)))


if __name__ == "__main__":
    unittest.main()
