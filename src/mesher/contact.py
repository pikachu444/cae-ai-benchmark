"""Nominal initial shell clearances in mm for a single-surface contact set."""

from itertools import combinations
from math import sqrt

import numpy as np
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkLine, vtkTriangle


# Allow 20 microns of geometric/rounding tolerance, not a solver gap adjustment.
GAP_TOLERANCE_MM = 0.02


def _triangle_distance2(a, b):
    """An edge may pierce a face or approach another edge away from any vertex."""
    if vtkTriangle.TrianglesIntersect(*a, *b):
        return 0.0
    best = min(vtkTriangle.DistanceToTriangle(p, *face)
               for points, face in ((a, b), (b, a)) for p in points)
    p, q = [0.0] * 3, [0.0] * 3
    s, t = reference(0.0), reference(0.0)
    for i in range(3):
        for j in range(3):
            best = min(best, vtkLine.DistanceBetweenLineSegments(
                a[i-1], a[i], b[j-1], b[j], p, q, s, t))
    return best


def _box_distances2(boxes, box):
    """Lower bounds on the squared distance to one axis-aligned box."""
    lo, hi = boxes
    d = np.maximum(0, np.maximum(lo - box[1], box[0] - hi))
    return np.einsum("ij,ij->i", d, d)


def _distance(a, b):
    """Search nearest boxes first, pruning only when no facet can improve the minimum."""
    faces_a, boxes_a, bounds_a = a
    faces_b, boxes_b, bounds_b = b
    lower = _box_distances2(boxes_a, bounds_b)
    reverse = _box_distances2(boxes_b, bounds_a)
    # For a nested assembly, the inner part's box may contain no outer facets,
    # while the outer part's box contains the entire inner part.
    if reverse.min() > lower.min():
        lower = reverse
        faces_a, boxes_a, faces_b, boxes_b = faces_b, boxes_b, faces_a, boxes_a
    best = float("inf")
    for i in np.argsort(lower):
        if lower[i] >= best:
            break
        distances = _box_distances2(boxes_b, (boxes_a[0][i], boxes_a[1][i]))
        for j in np.argsort(distances):
            if distances[j] >= best:
                break
            best = min(best, _triangle_distance2(faces_a[i], faces_b[j]))
    return sqrt(best)


def check_initial_gaps(nodes, quads, thickness):
    """Return minimum gap by part pair, using only IDs in the contact gauge map.

    Triangulate each midsurface quad along nodes 1–3, then subtract both
    nominal half-thicknesses. Welded parts retain their full contact gauges.
    """
    xyz = np.asarray(nodes, dtype=float)
    elements = np.asarray(quads, dtype=int)
    meshes = {}
    for pid in sorted(thickness):
        ids = elements[elements[:, 0] == pid, 1:] - 1
        if not len(ids):
            raise ValueError(f"Contact part {pid} has no shells")
        tris = ids[:,(0,1,2,0,2,3)].reshape(-1,3)
        # LS-DYNA encodes triangles with a repeated final id.
        faces = xyz[tris[tris[:,1] != tris[:,2]]]
        lo, hi = faces.min(axis=1), faces.max(axis=1)
        meshes[pid] = faces, (lo, hi), (lo.min(axis=0), hi.max(axis=0))

    gaps = {}
    for i, j in combinations(meshes, 2):
        distance = _distance(meshes[i], meshes[j])
        offset = (thickness[i] + thickness[j]) / 2
        gap = distance - offset
        if distance < offset - GAP_TOLERANCE_MM:
            raise ValueError(f"Initial contact overlap between parts {i} and {j}: "
                             f"gap {gap:.6g} mm (minimum {-GAP_TOLERANCE_MM} mm)")
        gaps[i, j] = gap
    return gaps
