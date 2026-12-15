"""Verify native pilot output and recover guided-tool histories in mm, ms, kg, kN."""
from __future__ import annotations

import csv
from pathlib import Path
from math import isclose
import re

from .qc import impactor_motion, read_history


def check_joints(starter: str, connectors: list[dict]) -> int:
    """Compare each resolved rigid body's secondaries, not just the card count."""
    expected = {w["id"]: sorted(w["nodes"]) for w in connectors}
    if len(expected) != len(connectors):
        raise ValueError("Duplicate weld identifier")
    found = set()
    # Starter repeats the body definitions before the inertia calculations.
    for block in re.split(r"^\s*RIGID BODY ID\s+", starter, flags=re.M)[1:]:
        header = re.match(r"(\d+)[ \t]+CONSTRAINEDNODALRIGIDBODY_", block)
        if not header:
            continue
        wid = int(header[1])
        nodes = re.search(r"^\s*SECONDARY NODES[ \t]*\n([ \t0-9]+)$", block, re.M)
        if (not re.search(r"NUMBER OF NODES\s+2\s*$", block, re.M) or not nodes
                or sorted(map(int, nodes[1].split())) != expected.get(wid)):
            raise ValueError(f"Unexpected Starter nodes for weld {wid}")
        found.add(wid)
    if expected.keys() - found:
        raise ValueError(f"Missing Starter welds {sorted(expected.keys() - found)}")
    return len(found)


def animation_time(path: Path) -> float:
    # anim_to_vtk emits FIELD FieldData, then TIME and its value.
    """Read the native animation time in milliseconds."""
    with path.open(encoding="latin-1") as frame:
        header = [frame.readline().strip() for _ in range(7)]
    if not header[5].startswith("TIME "):
        raise ValueError(f"Unexpected animation time in {path.name}")
    return float(header[6])


def check_mapping(deck: Path, meta: dict) -> dict:
    """Check effective settings in Starter and sample periods in the Engine deck."""
    stem = deck.with_suffix("")
    starter = deck.with_name(stem.name + "_0000.out").read_text(encoding="latin-1")
    engine = deck.with_name(stem.name + "_0001.rad").read_text(encoding="latin-1")
    for name in ("/ANIM/DT", "/ANIM/ELEM", "/TFILE", "/TH/NODE",
                 "/RBODY", "/INTER/TYPE25", "/MAT/LAW36"):
        if name not in starter:
            raise ValueError(f"Starter did not report {name}")
    for label, value in (("NUMBER OF INTEGRATION POINTS", 5), ("SHELL FORMULATION FLAG", 24)):
        values = re.findall(r"^\s*" + label + r"[. ]*=\s*(\d+)", starter, re.M)
        if len(values) < len(meta.get("parts", [1])) or any(int(v) != value for v in values):
            raise ValueError(f"Expected {label} = {value} in Starter")
    for line in starter.splitlines():
        if "PENETRAT" in line.upper() and "DE-ACTIVATION OF INITIAL PENETRATIONS" not in line:
            raise ValueError(f"Check Starter for penetration: {line.strip()}")
    verified = check_joints(starter, meta.get("connectors", []))
    if "wall_friction" in meta["params"]:
        # Starter repeats its interface listing. Check the two actual pairs
        # in one listing, so a duplicated self-contact cannot stand in for the wall.
        types = re.findall(r"^\s*CONTACT TYPES .*?\s+(\d+)\s*$", starter, re.M)
        friction = re.findall(r"^\s*FRICTION FACTOR[. ]+(\S+)", starter, re.M)
        expected = [meta["params"][key] for key in ("friction", "wall_friction")]
        if types[:2] != ["1", "2"] or len(friction) < 2 or not all(
                isclose(float(actual), target, rel_tol=1e-6)
                for actual, target in zip(friction[:2], expected)):
            raise ValueError("Expected separate tube and wall contacts with specified friction")
    for card, dt in (("/ANIM/DT", meta["animation_ms"]), ("/TFILE/4", meta["history_ms"])):
        match = re.search(r"^" + card + r"[ \t]*\n([^\n]+)", engine, re.M)
        if not match or not isclose(float(match[1].split()[-1]), dt):
            raise ValueError(f"Expected {card} interval of {dt} ms")
    if "/ANIM/ELEM/EPSP" not in engine:
        raise ValueError("Engine deck lacks plastic strain animation")
    period = meta["animation_ms"]
    n = int(meta["params"]["end_time"] / period) + 1
    for i in range(n):
        path = deck.with_name(f"{deck.stem}A{i+1:03d}.vtk")
        if not isclose(animation_time(path), i*period, abs_tol=0.005):
            raise ValueError(f"Unexpected animation time in {path.name}")
    return {"verified_welds": verified}


def export_history(deck: Path, meta: dict) -> dict:
    """Report +Z reaction on the impactor, averaged over the preceding TH interval.

    The guide fixes lateral and rotational DOFs only. With no gravity or other
    applied load, the change in Z momentum is the contact impulse. A tracked
    node supplies velocity if the rigid part's mass is on its independent node.
    """
    rows = read_history(deck.with_name(deck.stem + "T01.csv"))
    p = meta["params"]
    mass, momentum, source = impactor_motion(rows, meta)
    initial_ke = rows[0]["KINETIC ENERGY"]
    if not isclose(initial_ke, 0.5*mass*p["velocity"]**2, rel_tol=0.002):
        raise ValueError("Initial kinetic energy does not match guided impactor")
    force, speed = [0.0], [m / mass for m in momentum]
    for i in range(1, len(rows)):
        force.append((momentum[i] - momentum[i-1]) / (rows[i]["time"] - rows[i-1]["time"]))
    with (deck.parent / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        output = csv.writer(stream)
        output.writerow(["time_ms", "impactor_velocity_z_m_s", "impactor_force_z_kN",
                         "internal_J", "kinetic_J", "rotation_J", "hourglass_J", "contact_J"])
        for row, v, f in zip(rows, speed, force):
            output.writerow([row["time"], v, f, row["INTERNAL ENERGY"], row["KINETIC ENERGY"],
                             row["ROTATION ENERGY"], row["HOURGLASS ENERGY"], row["CONTACT ENERGY"]])
    stats = {
        "velocity_source": source, "peak_force_kN": max(force), "final_vz_m_s": speed[-1],
        "max_vz_m_s": max(speed), "initial_ke_J": initial_ke,
        "final_ke_J": rows[-1]["KINETIC ENERGY"], "final_ie_J": rows[-1]["INTERNAL ENERGY"],
        "min_contact_J": min(r["CONTACT ENERGY"] for r in rows),
        "max_contact_J": max(r["CONTACT ENERGY"] for r in rows),
        "final_contact_J": rows[-1]["CONTACT ENERGY"],
    }
    if "impactor_node" in meta:
        # The last sample can be several millimetres into rebound. Use the
        # largest downward displacement on the native 0.05 ms clock.
        dz = f"DATABASE_HISTORY_NODE {meta['impactor_node']} DZ"
        peak = -min(row[dz] for row in rows)
        stats["max_travel_mm"] = peak
        if meta["example"].startswith("E01"):
            # Fold stacks retain finite thickness. Flag entry into the last
            # quarter of a 200 mm tube after closing the initial free gap.
            stats["bottoming_out"] = peak - 0.25 >= 0.75 * 200
    return stats
