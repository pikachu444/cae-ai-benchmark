"""Structured quadrilateral shells and LS-DYNA keyword output. Units mm, ms, kg, kN."""
from __future__ import annotations

from math import ceil, cos, pi, radians, sin, sqrt, tan
from pathlib import Path
import re

import numpy as np

from ..materials import MATERIALS
from .keyword import write_deck


# Only vary gauges and loads outside the pilot envelope. Keep contact settings,
# categorical offsets, tool clearances and E10's road speeds in their own ranges.
def ood_axes(code: str, ranges: dict) -> list[str]:
    """Select extrapolatable gauges and loads, excluding E10 road speed."""
    return [key for key in ranges if "thickness" in key or key == "mass"
            or (key == "velocity" and code != "E10")]


def parameters(params: dict, ranges: dict, code: str) -> dict:
    """Resolve midpoint defaults and validate material, identity and OOD bounds."""
    if code in ("E06", "E07", "E10"):
        # Clear distance in mm across welded sheets, fixed at 0.1 in the main set.
        ranges = {**ranges, "assembly_gap": (0.05, 0.15)}
    unknown = params.keys() - ranges.keys() - {"run_id", "material", "ood"}
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")
    p = {"material": "DP590", "run_id": code, **params}
    # An explicit plan flag enables extrapolation. It isn't a physical input.
    extrapolate = ood_axes(code, ranges) if p.pop("ood", False) is True else ()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", p["run_id"]):
        raise ValueError("Invalid run id")
    if p["material"] not in MATERIALS:
        raise ValueError(f"Unknown material {p['material']}")
    for key, (low, high) in ranges.items():
        p[key] = float(p.get(key, (low + high) / 2))
        if key in extrapolate:
            margin = 0.1 * (high - low)
            low, high = low - margin, high + margin
        if not low <= p[key] <= high:
            raise ValueError(f"{key} must lie in [{low}, {high}]")
    return p


def steps(length: float) -> int:
    """Round the mesh span to at least one nominal 4 mm edge."""
    return max(1, round(length / 4))


class Model:
    """Part 2 translates along Z. Register additional deformable sheets with part()."""

    def __init__(self, example: str, params: dict) -> None:
        self.example, self.params = example, params
        self.nodes = []
        self.quads = []
        self.parts = {}
        self.fixed = []
        self.sheets = {}
        self.connectors = []
        self._node_parts = {}

    def part(self, pid: int, name: str, thickness: float) -> None:
        """Register a deformable sheet and its gauge in mm."""
        if pid == 2 or pid in self.sheets or thickness <= 0:
            raise ValueError(f"Invalid deformable part {pid}")
        self.sheets[pid] = (name, thickness)

    def weld(self, n1: int, n2: int) -> None:
        """An intact spot joint, represented by a two-node nodal rigid body."""
        pair = [self._node_parts[n1], self._node_parts[n2]]
        if pair[0] == pair[1] or any(pid not in self.sheets for pid in pair):
            raise ValueError("Welds must join two distinct deformable parts")
        self.connectors.append(dict(id=101 + len(self.connectors), nodes=[n1, n2], parts=pair))

    def node(self, pid: int, point: tuple[float, float, float]) -> int:
        """Append a point and return its one-based native identifier."""
        self.nodes.append(point)
        nid = len(self.nodes)
        self.parts.setdefault(pid, []).append(nid)
        self._node_parts[nid] = pid
        return nid

    def grid(self, pid: int, rows: list, closed: bool = False) -> None:
        """Join successive rows of node IDs, optionally wrapping the last column."""
        for a, b in zip(rows, rows[1:]):
            for i in range(len(a) if closed else len(a) - 1):
                j = (i + 1) % len(a)
                self.quads.append((pid, a[i], a[j], b[j], b[i]))

    def tube(
        self, *, round_section: bool = False, taper_ratio: float = 1.0, groove_depth: float = 0.0,
        groove_position: float = 16.0
    ) -> None:
        """200 mm tube, base at z=0. Groove center measured from the impact end."""
        if round_section:
            profile = [(cos(i*pi/24), sin(i*pi/24)) for i in range(48)]
        else:
            corners = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
            profile = [(x + (u-x)*i/12, y + (v-y)*i/12)
                       for (x, y), (u, v) in zip(corners, corners[1:]) for i in range(12)]
        rows = []
        for z in range(0, 201, 4):
            radius = 30 if round_section else 25 * (1 + (taper_ratio-1)*z/200)
            distance = abs(200 - z - groove_position)
            if distance < 10:
                radius -= groove_depth * (1 + cos(pi*distance/10)) / 2
            rows.append([self.node(1, (radius*x, radius*y, z)) for x, y in profile])
        self.grid(1, rows, closed=True)
        self.fixed.extend(rows[0])

    def platen(self, angle: float = 0.0) -> None:
        """Guided rigid wall. The low edge first touches the tube at x=-R."""
        a = radians(angle)
        r = 30 if self.example.startswith("E02") else 25
        gap = (1 + self.params["thickness"]) / 2 + 0.25
        z0 = 200 + r*tan(a) + gap/cos(a)
        # The bending tube can sweep its length plus the rim radius in +X.
        # At 30 degrees 296 mm along the incline still covers 256 mm in X.
        reach = 296 if angle else 56
        rows = [[self.node(2, (u*cos(a), y, z0 + u*sin(a)))
                 for u in range(-56, reach+1, 4)] for y in range(-56, 57, 4)]
        self.grid(2, rows)

    def hat(self, length: float, crown: float, height: float, flange: float) -> None:
        """Sweep a hat-shaped cross-section along the beam axis."""
        b = crown / 2
        path = [(-b-flange, 0), (-b, 0), (-b, height),
                (b, height), (b, 0), (b+flange, 0)]
        section = []
        for (y, z), (u, v) in zip(path, path[1:]):
            n = steps(abs(u-y) + abs(v-z))
            section.extend((y+(u-y)*i/n, z+(v-z)*i/n) for i in range(n))
        section.append(path[-1])
        n = steps(length)
        self.grid(1, [[self.node(1, ((i/n-0.5)*length, y, z))
                       for i in range(n+1)] for y, z in section])

    def plate(self, size: float) -> list[int]:
        """Mesh a square sheet and return its boundary node identifiers."""
        n = steps(size)
        axis = [(i/n-0.5)*size for i in range(n+1)]
        rows = [[self.node(1, (x, y, 0)) for x in axis] for y in axis]
        self.grid(1, rows)
        return rows[0] + rows[-1] + [r[i] for r in rows[1:-1] for i in (0, -1)]

    def cylinder(self, pid: int, x: float, z: float, radius: float, width: float) -> None:
        """Create a periodic cylindrical shell along the Y axis."""
        n, m = 4 * steps(pi*radius/2), steps(width)
        angles = [2*pi*i/n for i in range(n)]
        self.grid(pid, [[self.node(pid, (x + radius*cos(a), width*(j/m-0.5),
                                        z - radius*sin(a))) for a in angles]
                        for j in range(m+1)], closed=True)

    def sphere(self, pid: int, x: float, z: float, radius: float) -> None:
        """Project six stitched cube faces onto a sphere, avoiding polar triangles."""
        # The longest edge is on the central great circle. Giving that arc up
        # to 5 mm avoids unnecessarily short edges at the cube seams.
        n = ceil(pi * radius / 20)
        vertices = {}
        for axis in range(3):
            for sign in (-1, 1):
                rows = []
                for j in range(-n, n+1):
                    row = []
                    for i in range(-n, n+1):
                        key = (sign*n, sign*i, j)
                        key = key[-axis:] + key[:-axis]
                        if key not in vertices:
                            u, v, w = (tan(pi*k/(4*n)) for k in key)
                            s = radius / sqrt(u*u + v*v + w*w)
                            vertices[key] = self.node(pid, (x+s*u, s*v, z+s*w))
                        row.append(vertices[key])
                    rows.append(row)
                self.grid(pid, rows)

    def area(self, pid: int) -> float:
        """Sum quadrilateral areas in square millimeters for one part."""
        elems = np.array([q[1:] for q in self.quads if q[0] == pid])
        a, b, c, d = np.asarray(self.nodes)[elems-1].transpose(1, 0, 2)
        return float(np.linalg.norm(np.cross(c-a, d-b), axis=1).sum() / 2)

    def write(
        self, out_dir: Path, *, mass: float, velocity: float, end_time: float,
        wall_friction: float | None = None,
    ) -> Path:
        """Write this assembly using the study keyword format."""
        return write_deck(self, out_dir, mass=mass, velocity=velocity, end_time=end_time,
                          wall_friction=wall_friction)
