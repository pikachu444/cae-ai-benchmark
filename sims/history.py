"""Verify native pilot output and recover guided-tool histories in mm, ms, kg, kN."""

import csv
from math import isclose
import re

if __package__:
    from .qc import read_history
else:
    from qc import read_history


def check_mapping(deck, meta):
    """Check effective settings in Starter and sample periods in the Engine deck."""
    stem = deck.with_suffix("")
    starter = deck.with_name(stem.name + "_0000.out").read_text(encoding="latin-1")
    engine = deck.with_name(stem.name + "_0001.rad").read_text(encoding="latin-1")
    for name in ("/ANIM/DT", "/ANIM/ELEM", "/TFILE", "/TH/NODE",
                 "/RBODY", "/INTER/TYPE25", "/MAT/LAW36"):
        if name not in starter:
            raise ValueError(f"Starter did not report {name}")
    for label, value in (("NUMBER OF INTEGRATION POINTS", 5), ("SHELL FORMULATION FLAG", 24)):
        match = re.search(r"^\s*" + label + r"[. ]*=\s*(\d+)", starter, re.M)
        if not match or int(match[1]) != value:
            raise ValueError(f"Expected {label} = {value} in Starter")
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
        with path.open(encoding="latin-1") as frame:
            # anim_to_vtk emits FIELD FieldData, then TIME and its value.
            header = [frame.readline().strip() for _ in range(7)]
        if not header[5].startswith("TIME ") or abs(float(header[6]) - i*period) > 0.005:
            raise ValueError(f"Unexpected animation time in {path.name}")


def export_history(deck, meta):
    """Report +Z reaction on the impactor, averaged over the preceding TH interval.

    The guide fixes lateral and rotational DOFs only. With no gravity or other
    applied load, the change in Z momentum is the contact impulse. A tracked
    node supplies velocity if the rigid part's mass is on its independent node.
    """
    rows = read_history(deck.with_name(deck.stem + "T01.csv"))
    p, dt = meta["params"], meta["history_ms"]
    if len(rows) < 2 or rows[0]["time"] != 0 or rows[-1]["time"] < p["end_time"]-dt-0.005:
        raise ValueError("Missing or truncated impact history")
    if any(abs(b["time"] - a["time"] - dt) > 0.005 for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Unexpected time-history spacing, expected {dt} ms")
    first = rows[0]
    mass = p["mass"]
    if (isclose(first.get("impactor MASS", 0), mass, rel_tol=0.001)
            and isclose(first.get("impactor ZMOM", 0), -mass*p["velocity"], rel_tol=0.001)):
        mass = first["impactor MASS"]
        momentum = [row["impactor ZMOM"] for row in rows]
        source = "part momentum"
    else:
        vz = [k for k, v in first.items() if k.upper().endswith(" VZ")
              and isclose(v, -p["velocity"], rel_tol=0.001)]
        if len(vz) != 1:
            raise ValueError("No unique impactor velocity matching initial conditions")
        momentum = [row[vz[0]] * mass for row in rows]
        source = vz[0]
    initial_ke = first["KINETIC ENERGY"]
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
    return {
        "velocity_source": source, "peak_force_kN": max(force), "final_vz_m_s": speed[-1],
        "max_vz_m_s": max(speed), "initial_ke_J": initial_ke,
        "final_ke_J": rows[-1]["KINETIC ENERGY"], "final_ie_J": rows[-1]["INTERNAL ENERGY"],
    }
