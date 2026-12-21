"""Targeted PhysicsNeMo 2.3.0 regression checks. No optimizer, no test cases."""

import unittest
from types import SimpleNamespace
import torch
from context import V
from fit_l2 import CrashDataset, FieldStats, build_model, predict
from l2_core import fix_fig_axes, deformable_nodes, indices
from crashbench.models.baselines._scatter import physicsnemo_scatter

with physicsnemo_scatter():
    from physicsnemo.models.figconvnet.geometries import GridFeatures, grid_init
    from physicsnemo.models.figconvnet.grid_feature_group import (
        GridFeatureGroup,
        GridFeaturesGroupIntraCommunication,
    )

torch.set_num_threads(1)


def grids():
    """Two anisotropic grids sharing one domain. Measure X, Y and Z simultaneously."""
    outputs = []
    for shape in ((3, 4, 5), (6, 3, 2)):
        coords = grid_init((5.0, 6.0, 7.0), (-1.0, -2.0, -3.0), shape)[None]
        outputs.append(GridFeatures(coords, coords.clone().requires_grad_(True)))
    return GridFeatureGroup(outputs)


class PhysicsTest(unittest.TestCase):
    def test_time(self):
        self.assertEqual(indices(torch.arange(13) * 0.5, True), [4, 8, 12])
        self.assertEqual(
            indices(torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.05]), True), [4, 8]
        )
        with self.assertRaises(ValueError):
            indices(torch.tensor([0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5, 4.0, 4.5]), True)

    def test_support(self):
        mesh = SimpleNamespace(
            coords=torch.zeros(8, 3),
            shells=torch.arange(8).view(4, 2),
            material_id=torch.tensor([1, 3, 3, 3]),
        )
        self.assertEqual(deformable_nodes(mesh).tolist(), [True, True] + [False] * 6)
        data = CrashDataset(
            V / "out/armadillo_data/index.csv", "val", ["E03"], data_root=V / "out/armadillo_data"
        )
        mesh = data.sample(0, 1).mesh
        mask = deformable_nodes(mesh)
        print("E03 from first val", len(mask), int((mesh.node_part != 2).sum()), int(mask.sum()))
        self.assertEqual(mesh.node_part[mask].unique().tolist(), [1])

    def test_axes(self):
        original = GridFeaturesGroupIntraCommunication()
        with torch.no_grad():
            group = original(grids())
        before = float((group[0].features.detach() - 2 * group[0].vertices).abs().max())
        self.assertGreater(before, 1.0)
        for operation in ["sum", "mul"]:
            group = grids()
            inputs = [item.features for item in group]
            layer = fix_fig_axes(GridFeaturesGroupIntraCommunication(operation))
            output = layer(group)
            errors = []
            for grid in output:
                expected = grid.vertices * 2 if operation == "sum" else grid.vertices**2
                errors.append(float((grid.features.detach() - expected).abs().max()))
                torch.testing.assert_close(grid.features, expected, atol=1e-5, rtol=1e-5)
            print("grid", operation, "original sum", before, "after", max(errors))
            gradients = torch.autograd.grad(sum(grid.features.sum() for grid in output), inputs)
            self.assertTrue(all(grad.isfinite().all() for grad in gradients))
        self.assertNotIn("forward", original.__dict__)

    def test_model(self):
        train = CrashDataset(
            V / "out/armadillo_data/index.csv",
            "train",
            ["E04"],
            data_root=V / "out/armadillo_data",
            limit=2,
            seed=41,
        )
        stats = FieldStats.fit(train)
        torch.manual_seed(41)
        model = build_model(dict(model="figconvunet", model_args={}, checkpointing=False), stats)
        count = sum(
            isinstance(child, GridFeaturesGroupIntraCommunication) and "forward" in child.__dict__
            for child in model.modules()
        )
        print("corrected blocks", count)
        self.assertGreater(count, 0)
        sample = train.sample(0, 1)
        pred = predict(model, [sample], stats)[0]["displacement"]
        self.assertEqual(pred.shape, sample.mesh.coords.shape)
        pred.square().mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None))


if __name__ == "__main__":
    unittest.main()
