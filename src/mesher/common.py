"""Structured quadrilateral shells and LS-DYNA keyword output. Units mm, ms, kg, kN."""

import json
from collections import Counter
from math import ceil, cos, pi, radians, sin, sqrt, tan
from pathlib import Path
import re

import numpy as np

from .materials import MATERIALS, material_cards


# Only vary gauges and loads outside the pilot envelope. Keep contact settings,
# categorical offsets, tool clearances and E10's road speeds in their own ranges.
def ood_axes(code, ranges):
    return [key for key in ranges if "thickness" in key or key == "mass"
            or (key == "velocity" and code != "E10")]


def parameters(params, ranges, code):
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


def card(*fields):
    """Right-aligned ten-column fields. Never silently move a following field."""
    line = ""
    for value in fields:
        for precision in range(9, 0, -1):
            s = str(value) if isinstance(value, int) else f"{value:.{precision}g}"
            if len(s) <= 10:
                break
        else:
            raise ValueError(f"Cannot format {value!r}")
        line += s.rjust(10)
    return line


def node_set(sid, ids):
    return ["*SET_NODE_LIST", card(sid),
            *(card(*ids[i:i + 8]) for i in range(0, len(ids), 8))]


def steps(length):
    return max(1, round(length / 4))


class Model:
    """Part 2 translates along Z. Register additional deformable sheets with part()."""

    def __init__(self, example, params):
        self.example, self.params = example, params
        self.nodes = []
        self.quads = []
        self.parts = {}
        self.fixed = []
        self.sheets = {}
        self.connectors = []
        self._node_parts = {}

    def part(self, pid, name, thickness):
        if pid == 2 or pid in self.sheets or thickness <= 0:
            raise ValueError(f"Invalid deformable part {pid}")
        self.sheets[pid] = (name, thickness)

    def weld(self, n1, n2):
        """An intact spot joint, represented by a two-node nodal rigid body."""
        pair = [self._node_parts[n1], self._node_parts[n2]]
        if pair[0] == pair[1] or any(pid not in self.sheets for pid in pair):
            raise ValueError("Welds must join two distinct deformable parts")
        self.connectors.append(dict(id=101 + len(self.connectors), nodes=[n1, n2], parts=pair))

    def node(self, pid, point):
        self.nodes.append(point)
        nid = len(self.nodes)
        self.parts.setdefault(pid, []).append(nid)
        self._node_parts[nid] = pid
        return nid

    def grid(self, pid, rows, closed=False):
        """Join successive rows of node IDs, optionally wrapping the last column."""
        for a, b in zip(rows, rows[1:]):
            for i in range(len(a) if closed else len(a) - 1):
                j = (i + 1) % len(a)
                self.quads.append((pid, a[i], a[j], b[j], b[i]))

    def tube(self, *, round_section=False, taper_ratio=1.0,
             groove_depth=0.0, groove_position=16.0):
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

    def platen(self, angle=0.0):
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

    def hat(self, length, crown, height, flange):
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

    def plate(self, size):
        n = steps(size)
        axis = [(i/n-0.5)*size for i in range(n+1)]
        rows = [[self.node(1, (x, y, 0)) for x in axis] for y in axis]
        self.grid(1, rows)
        return rows[0] + rows[-1] + [r[i] for r in rows[1:-1] for i in (0, -1)]

    def cylinder(self, pid, x, z, radius, width):
        n, m = 4 * steps(pi*radius/2), steps(width)
        angles = [2*pi*i/n for i in range(n)]
        self.grid(pid, [[self.node(pid, (x + radius*cos(a), width*(j/m-0.5),
                                        z - radius*sin(a))) for a in angles]
                        for j in range(m+1)], closed=True)

    def sphere(self, pid, x, z, radius):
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

    def area(self, pid):
        elems = np.array([q[1:] for q in self.quads if q[0] == pid])
        a, b, c, d = np.asarray(self.nodes)[elems-1].transpose(1, 0, 2)
        return float(np.linalg.norm(np.cross(c-a, d-b), axis=1).sum() / 2)

    def write(self, out_dir, *, mass, velocity, end_time, wall_friction=None):
        if len(self.nodes) + len(self.connectors) + 1 >= 30000:
            raise ValueError("Model exceeds the node budget")
        p = self.params
        sheets = self.sheets or {1: ("specimen", p["thickness"])}
        rigid = {2: "impactor", 3: "support_left", 4: "support_right"}
        if self.sheets and set(self.parts) != set(sheets) | {2}:
            raise ValueError("Every sheet must have a mesh and a section")
        counts = Counter(q[0] for q in self.quads)
        parts = []
        thickness = {}
        lines = ["*KEYWORD", "*TITLE", f"{self.example} {p['run_id']} | mm ms kg kN",
                 "*CONTROL_TERMINATION", card(end_time),
                 "*DATABASE_BINARY_D3PLOT", card(0.5),
                 "*DATABASE_GLSTAT", card(0.05),
                 "*DATABASE_MATSUM", card(0.05),
                 "*DATABASE_NODOUT", card(0.05),
                 "*DATABASE_HISTORY_NODE", card(self.parts[2][0])]
        for pid in sorted(self.parts):
            name, t = sheets[pid] if pid in sheets else (rigid[pid], 1.0)
            thickness[pid] = t
            parts.append(dict(id=pid, name=name, thickness=t, elements=counts[pid],
                              material=p["material"] if pid in sheets else "MAT_RIGID",
                              rigid=pid not in sheets))
            # LS-DYNA BT, 5 points. OpenCourant maps this to physically stabilized
            # QEPH (ISHELL=24). Its *HOURGLASS 4/5 mapping is for solid elements.
            lines.extend(["*PART", name, card(pid, pid, 1 if pid in sheets else pid),
                          "*SECTION_SHELL", card(pid, 2, 0.833333, 5), card(t, t, t, t)])
            if pid == 1:
                lines.extend(material_cards(p["material"], card))
            elif pid not in sheets:
                rho = mass / (self.area(pid)*t) if pid == 2 else MATERIALS["DP590"].density
                lines.extend(["*MAT_RIGID", card(pid, rho, 210, 0.3),
                              card(1, 4 if pid == 2 else 7, 7), card(0)])

        contact_parts = sorted(self.parts if wall_friction is None else sheets)
        if len(sheets) > 1:
            from .contact import check_initial_gaps

            check_initial_gaps(self.nodes, self.quads, {i: thickness[i] for i in contact_parts})

        lines.append("*NODE")
        lines.extend(f"{i:8d}{x:16.8f}{y:16.8f}{z:16.8f}"
                     for i, (x, y, z) in enumerate(self.nodes, 1))
        lines.append("*ELEMENT_SHELL")
        lines.extend("".join(f"{v:8d}" for v in (eid, *quad))
                     for eid, quad in enumerate(self.quads, 1))
        if self.fixed:
            lines.extend(node_set(1, self.fixed))
            lines.extend(["*BOUNDARY_SPC_SET", card(1, 0, 1, 1, 1, 1, 1, 1)])
        lines.extend(node_set(2, self.parts[2]))
        unavailable = set(self.fixed)
        for joint in self.connectors:
            wid, nodes = joint["id"], joint["nodes"]
            if unavailable.intersection(nodes):
                raise ValueError("A weld node cannot also be fixed or in another weld")
            unavailable.update(nodes)
            lines.extend(node_set(wid, nodes))
            lines.extend(["*CONSTRAINED_NODAL_RIGID_BODY", card(wid, 0, wid, 0)])

        # SSTYP 5 includes every part. A separate wall interface uses a
        # single part (3) or a part set (2) so no pair is counted twice.
        sid, stype = 1, 3
        if wall_friction is not None and len(sheets) > 1:
            sid, stype = 10, 2
            lines.extend(["*SET_PART_LIST", card(sid), card(*contact_parts)])
        scope = card(0, 0, 5) if wall_friction is None else card(sid, 0, stype)
        scales = card(1, 1, 0, 0, 1, 1, 1, 1)
        lines.extend(["*INITIAL_VELOCITY", card(2), card(0, 0, -velocity),
                      "*CONTACT_AUTOMATIC_SINGLE_SURFACE", scope,
                      card(p["friction"], p["friction"]), scales])
        if wall_friction is not None:
            lines.extend(["*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE", card(sid, 2, stype, 3),
                          card(wall_friction, wall_friction), scales])
        lines.append("*END")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        deck = out / f"{p['run_id']}.k"
        deck.write_text("\n".join(lines) + "\n", encoding="ascii")
        meta = {
            "example": self.example, "run_id": p["run_id"], "units": "mm ms kg kN",
            "params": {**p, "mass": mass, "velocity": velocity, "end_time": end_time},
            "nodes": len(self.nodes), "elements": len(self.quads),
            "parts": parts, "part_ids": sorted(self.parts), "part_id": [q[0] for q in self.quads],
            "thickness": [thickness[q[0]] for q in self.quads], "connectors": self.connectors,
            "contact": {"keyword": "*CONTACT_AUTOMATIC_SINGLE_SURFACE", "friction": p["friction"],
                        "parts": contact_parts},
            "impactor_node": self.parts[2][0], "elform": 2, "nip": 5,
            "expected_opencourant_ishell": 24, "animation_ms": 0.5, "history_ms": 0.05,
        }
        if wall_friction is not None:
            meta["params"]["wall_friction"] = wall_friction
            meta["contact"]["tool"] = dict(keyword="*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
                                           friction=wall_friction, part=2, targets=sorted(sheets))
        deck.with_suffix(".json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
        return deck
