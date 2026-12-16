import os
import tempfile
import unittest
from dataclasses import replace
from math import ceil
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
import torch

torch.set_num_threads(2)

from crashbench.models.crashtral_lite import CrashtralLite, build_patches
from crashbench.data import CrashDataset
from tests.fixtures import fixture_index
from tests.fixtures.static import static_root


class PatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = CrashDataset(fixture_index(), split="train")[0]

    def test_connected_cells_and_weld_mask(self):
        mesh = self.sample.mesh
        layout = build_patches(mesh, patch_size=32)
        patches = layout.element_patch
        p = len(layout.patch_part)
        self.assertEqual(p, sum(ceil(int((mesh.part_id == i).sum()) / 32)
                                for i in mesh.part_id.unique()))
        self.assertTrue(torch.equal(layout.part_ids[layout.patch_part[patches]], mesh.part_id))
        for label in range(p):
            cells = [set(s) for s in mesh.shells[patches == label].tolist()]
            frontier = [cells.pop()]
            while frontier:
                shell = frontier.pop()
                neighbors = [cell for cell in cells if len(cell & shell) >= 2]
                for neighbor in neighbors:
                    cells.remove(neighbor)
                frontier.extend(neighbors)
            self.assertFalse(cells, f"Patch {label} is disconnected")

        self.assertTrue(torch.equal(layout.allowed, layout.allowed.T))
        for row, endpoints in zip(layout.allowed[-len(mesh.pairs):], mesh.pairs):
            incident = torch.isin(mesh.shells, endpoints).any(1)
            joined = torch.unique(patches[incident])
            self.assertTrue(torch.equal(row.nonzero().flatten(), joined))

    def test_disconnected_sheets_in_one_part(self):
        mesh = self.sample.mesh
        mesh = replace(mesh, part_id=torch.ones_like(mesh.part_id),
                       node_part=torch.ones_like(mesh.node_part),
                       pairs=mesh.pairs[:0], parts=mesh.parts[:0], key="disjoint")
        layout = build_patches(mesh, patch_size=len(mesh.shells))
        self.assertEqual(len(layout.patch_part), 2)
        self.assertTrue(layout.allowed.all())
        self.assertTrue((layout.node_patches[:, 1:] == -1).all())

    def test_cached_query_without_connectors(self):
        mesh = self.sample.mesh
        mesh = replace(mesh, pairs=mesh.pairs[:0], parts=mesh.parts[:0], key="no-welds")
        model = CrashtralLite().eval()
        self.assertIs(model.layout(mesh), model.layout(mesh))
        with torch.no_grad():
            a = model(mesh, self.sample.params, torch.tensor(0.0))
            b = model(mesh, self.sample.params, torch.tensor(2.0))
        for name in a:
            self.assertTrue(torch.isfinite(a[name]).all())
            self.assertFalse(torch.allclose(a[name], b[name]))


class TetPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as work:
            data = CrashDataset(static_root(Path(work), train=2, test=0), examples=["E8"])
            cls.first, cls.second = data[0].mesh, data[1].mesh

    def test_patches_follow_shared_quadratic_faces_within_parts(self):
        mesh = self.first
        layout = build_patches(mesh)
        self.assertEqual(layout.element_patch.tolist(), [0, 0, 1])
        self.assertEqual(layout.part_ids[layout.patch_part].tolist(), [1, 2])
        self.assertEqual(layout.allowed.shape, (5, 5))  # two patches, two parts and global
        self.assertTrue(layout.allowed.all())
        for i, incident in enumerate(layout.node_patches):
            expected = layout.element_patch[(mesh.tets == i).any(1)]
            self.assertEqual(set(incident[incident >= 0].tolist()), set(expected.tolist()))
        # The last two tets share an edge but no face, even when assigned to one part.
        isolated = replace(mesh, part_id=torch.tensor([2, 1, 1]))
        self.assertEqual(len(build_patches(isolated).patch_part), 3)
        separated = mesh.tets.clone()
        separated[1, 4] = mesh.tets[2, 9]  # same three corners, distinct midside attachment
        self.assertEqual(len(build_patches(replace(mesh, tets=separated)).patch_part), 3)

    @torch.no_grad()
    def test_static_queries_use_params_and_morphed_geometry_without_time(self):
        model = CrashtralLite(static_param_dim=6).eval()
        self.assertIs(model.layout(self.first), model.layout(self.second))
        params = torch.zeros(6)
        a = model(self.first, params, torch.tensor(0.0))
        self.assertEqual(set(a), {"displacement"})
        self.assertEqual(a["displacement"].shape, self.first.coords.shape)
        torch.testing.assert_close(model(self.first, params, torch.tensor(9.0)), a, atol=0, rtol=0)
        b = model(self.second, params, torch.tensor(0.0))
        c = model(self.first, params + 1, torch.tensor(0.0))
        self.assertFalse(torch.equal(a["displacement"], b["displacement"]))
        self.assertFalse(torch.equal(a["displacement"], c["displacement"]))
        packed = model([self.first, self.second], torch.stack([params, params]), torch.zeros(2))
        torch.testing.assert_close(packed, [a, b], rtol=1e-4, atol=1e-5)
