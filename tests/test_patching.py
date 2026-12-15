import os
import unittest
from dataclasses import replace
from math import ceil

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
import torch

torch.set_num_threads(2)

from crashbench.models.crashtral_lite import CrashtralLite, build_patches
from crashbench.data import CrashDataset
from tests.fixtures import fixture_index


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
