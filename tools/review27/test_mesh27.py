from unittest import TestCase
import numpy as np
from mesh27 import graph,grids,rd,V,EX


class Mesh(TestCase):
    def test_reference(self):
        for ex in ("E03","E08","E10"):
            self.assertTrue(rd(V/"out/review24/scales"/(ex+".json"))["radii"][0]>0)
        self.assertEqual(len(set(EX)),15)

    def test_graph(self):
        xyz=np.arange(36*3).reshape(36,3).astype(float)
        edge=np.stack([np.arange(34),np.arange(1,35)])
        d=graph(xyz,edge)
        self.assertEqual(d["components"],2)
        self.assertAlmostEqual(d["isolated"],100/36)
        self.assertLess(d["hop15_component"],100)

    def test_bounds(self):
        g=grids(np.array([[0.,0.,0.],[2.2,0,0.]]),dict(aabb_min=[-1.,-1.,-1.],aabb_max=[3.,3.,3.]))
        self.assertEqual(g["fig_old_out"],50.)
        self.assertEqual(g["fig_out"],0.)
