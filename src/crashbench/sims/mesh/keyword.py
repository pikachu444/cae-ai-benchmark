"""Serialize a validated shell assembly and its matching metadata."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..materials import MATERIALS, material_cards

if TYPE_CHECKING:
    from . import Model


def card(*fields: float | int) -> str:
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


def node_set(sid: int, ids: list) -> list[str]:
    """Encode a node set with eight identifiers per keyword line."""
    return ["*SET_NODE_LIST", card(sid),
            *(card(*ids[i:i + 8]) for i in range(0, len(ids), 8))]


def write_deck(
    model: Model, out_dir: Path, *, mass: float, velocity: float, end_time: float,
    wall_friction: float | None = None,
) -> Path:
    """Emit the keyword input and matching mesh and parameter metadata."""
    if len(model.nodes) + len(model.connectors) + 1 >= 30000:
        raise ValueError("Model exceeds the node budget")
    p = model.params
    sheets = model.sheets or {1: ("specimen", p["thickness"])}
    rigid = {2: "impactor", 3: "support_left", 4: "support_right"}
    if model.sheets and set(model.parts) != set(sheets) | {2}:
        raise ValueError("Every sheet must have a mesh and a section")
    counts = Counter(q[0] for q in model.quads)
    parts = []
    thickness = {}
    lines = ["*KEYWORD", "*TITLE", f"{model.example} {p['run_id']} | mm ms kg kN",
             "*CONTROL_TERMINATION", card(end_time),
             "*DATABASE_BINARY_D3PLOT", card(0.5),
             "*DATABASE_GLSTAT", card(0.05),
             "*DATABASE_MATSUM", card(0.05),
             "*DATABASE_NODOUT", card(0.05),
             "*DATABASE_HISTORY_NODE", card(model.parts[2][0])]
    for pid in sorted(model.parts):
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
            rho = mass / (model.area(pid)*t) if pid == 2 else MATERIALS["DP590"].density
            lines.extend(["*MAT_RIGID", card(pid, rho, 210, 0.3),
                          card(1, 4 if pid == 2 else 7, 7), card(0)])

    lines.append("*NODE")
    lines.extend(f"{i:8d}{x:16.8f}{y:16.8f}{z:16.8f}"
                 for i, (x, y, z) in enumerate(model.nodes, 1))
    lines.append("*ELEMENT_SHELL")
    lines.extend("".join(f"{v:8d}" for v in (eid, *quad))
                 for eid, quad in enumerate(model.quads, 1))
    if model.fixed:
        lines.extend(node_set(1, model.fixed))
        lines.extend(["*BOUNDARY_SPC_SET", card(1, 0, 1, 1, 1, 1, 1, 1)])
    lines.extend(node_set(2, model.parts[2]))
    unavailable = set(model.fixed)
    for joint in model.connectors:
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
        lines.extend(["*SET_PART_LIST", card(sid), card(*sorted(sheets))])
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
        "example": model.example, "run_id": p["run_id"], "units": "mm ms kg kN",
        "params": {**p, "mass": mass, "velocity": velocity, "end_time": end_time},
        "nodes": len(model.nodes), "elements": len(model.quads),
        "parts": parts, "part_ids": sorted(model.parts), "part_id": [q[0] for q in model.quads],
        "thickness": [thickness[q[0]] for q in model.quads], "connectors": model.connectors,
        "contact": {"keyword": "*CONTACT_AUTOMATIC_SINGLE_SURFACE", "friction": p["friction"],
                    "parts": sorted(model.parts if wall_friction is None else sheets)},
        "impactor_node": model.parts[2][0], "elform": 2, "nip": 5,
        "expected_opencourant_ishell": 24, "animation_ms": 0.5, "history_ms": 0.05,
    }
    if wall_friction is not None:
        meta["params"]["wall_friction"] = wall_friction
        meta["contact"]["tool"] = dict(keyword="*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
                                       friction=wall_friction, part=2, targets=sorted(sheets))
    deck.with_suffix(".json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return deck
