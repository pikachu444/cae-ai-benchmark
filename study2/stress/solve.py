"""Solve the study-2 crash designs (01 side member, 02 bumper) again with stress output.

The keyword decks are used as they are. Only the engine file changes: every original request
stays, the H3D interval becomes 0.5 ms, and von Mises stress, layer stresses, plastic strain
and the TMAX requests are added.

    OPENCOURANT=/path/to/OpenCourant python solve.py DECKS OUTPUT --jobs 4

A design whose .json exists in OUTPUT is skipped, so the command can be repeated until done.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import medfilt

from h3d import H3D

SPLIT = Path(__file__).resolve().parents[1] / "conf/split.csv"
LAYERS = 5
RIGID = 2  # part ID of the impactor
CARDS = """/H3D/SHELL/VONM
/H3D/SHELL/VONM/TMAX
/H3D/SHELL/EPSP/NPT=ALL
/H3D/SHELL/TENS/STRESS/NPT=ALL
/H3D/SHELL/TENS/STRESS/TMAX
/H3D/SHELL/TENS/STRAIN/TMAX
"""
# DP590 flow curve of the decks (GPa over effective plastic strain).
STRAIN = np.array([0.0, 0.01, 0.03, 0.06, 0.10, 0.16, 0.30, 0.60])
FLOW = np.array([0.365, 0.430, 0.495, 0.550, 0.600, 0.665, 0.735, 0.820])


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def flow_stress(strain):
    """Yield stress; the solver continues the last slope of the table beyond its end."""
    slope = (FLOW[-1] - FLOW[-2]) / (STRAIN[-1] - STRAIN[-2])
    return np.where(
        strain > STRAIN[-1], FLOW[-1] + slope * (strain - STRAIN[-1]), np.interp(strain, STRAIN, FLOW)
    )


def engine_file(original):
    head = "/H3D/DT\n0 0.05\n"
    if not original.startswith(head) or "/H3D/NODA/DIS/TMAX" not in original:
        raise ValueError("unexpected engine file")
    return "/H3D/DT\n0 0.5\n" + original[len(head) :] + CARDS


def tool(folder, name, *args):
    root = Path(os.environ["OPENCOURANT"])
    lib = root / "extlib"
    env = dict(
        os.environ,
        RAD_CFG_PATH=str(root / "hm_cfg_files"),
        RAD_H3D_PATH=str(lib / "h3d/lib/linux64"),
        LD_LIBRARY_PATH=f"{lib / 'hm_reader/linux64'}:{lib / 'h3d/lib/linux64'}",
        OMP_NUM_THREADS="1",
        KMP_STACKSIZE="400m",
    )
    with (folder / f"{name}.log").open("w") as log:
        command = [str(root / f"exec/{name}_linux64_gf"), *args]
        subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def history(folder, key, meta):
    """Every-cycle channels needed for the checks, as a dict of arrays."""
    tool(folder, "th_to_csv", key + "T01")
    path = folder / (key + "T01.csv")
    with path.open(encoding="latin-1", newline="") as f:
        # Node and interface labels can end in stray bytes, so keep only the printable part.
        names = [" ".join(re.sub(r"[^\x20-\x7e].*", "", x).split()) for x in next(csv.reader([f.readline()]))]
    node = f"DATABASE_HISTORY_NODE {meta['impactor_node']} "
    want = dict(
        time="time", internal="INTERNAL ENERGY", kinetic="KINETIC ENERGY", rotation="ROTATION ENERGY",
        work="EXTERNAL WORK", hourglass="HOURGLASS ENERGY", added="ADDED MASS", step="TIME STEP",
    )  # fmt: skip
    columns = {k: names.index(v) for k, v in want.items()}
    for k, label in dict(dz=node + "DZ", vz=node + "VZ", az=node + "AZ").items():
        columns[k] = next(i for i, x in enumerate(names) if x.startswith(label))
    for k, label in dict(fn="FNZ", ft="FTZ").items():
        columns[k] = next(i for i, x in enumerate(names) if x.startswith("TH-INTER 2 ") and f" {label}" in x)
    parts = [i for i, x in enumerate(names) if x.endswith(" HE")]
    if len(parts) != len(meta["part_ids"]):
        raise ValueError("part hourglass channels")
    # Name-independent order: one column list, then the part channels.
    use = list(columns.values()) + parts
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=use, encoding="latin-1")
    path.unlink()
    if not np.isfinite(data).all():
        raise ValueError("non-finite history")
    channels = {k: data[:, i] for i, k in enumerate(columns)}
    channels["part_hourglass"] = data[:, len(columns) :]
    return channels


def quality(folder, key, meta, h):
    """The acceptance rules of the first study-2 solves (src/pc_val10.py, review)."""
    listing = (folder / (key + "_0001.out")).read_text("latin-1")
    mass = meta["params"]["mass"]
    t, v, step = h["time"], h["vz"], h["step"]
    force = h["az"] * mass
    peak = int(force.argmax())
    width = (step[:-1] + step[1:]) / 2
    # The Linux build writes the interface force itself, the Windows build of the first solves its
    # impulse. For one to three cycles after a sudden change of the time step the written force is
    # a few per cent off while the acceleration stays smooth, so single cycles are filtered out
    # before the peaks are compared. The impulse must agree as well.
    written = -(h["fn"] + h["ft"])
    contact = medfilt(written, 7)
    impulse = float((written[1:] * width).sum() / (mass * (v[-1] - v[0])))
    momentum = mass * np.diff(v)[1:] / width[:-1]
    touched = t[np.abs(force) > 1e-6]
    quiet = float(t[-1] - touched[-1]) if len(touched) else 0.0
    energy = h["internal"] + h["kinetic"] + h["rotation"]
    drift = np.abs(energy / (energy[0] + h["work"] - h["work"][0]) - 1).max()
    printed = [
        abs(float(x)) / 100 for x in re.findall(r"^\s*\d+\s+\S+\s+\S+\s+.*?(-?\d+\.\d+)%", listing, re.M)
    ]
    loaded = h["internal"] > 1e-6 * energy[0]
    report = dict(
        normal_termination="NORMAL TERMINATION" in listing and "ERROR TERMINATION" not in listing,
        negative_volume=bool(re.search("NEGATIVE VOLUME", listing, re.I)),
        cycles=int(re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", listing)[1]),
        samples=len(t),
        t_ms=float(t[-1]),
        energy=float(max(drift, *printed)),
        hourglass=float(np.abs(h["hourglass"][loaded] / h["internal"][loaded]).max()),
        part_hourglass=float(np.abs(h["part_hourglass"][-1]).sum() / h["internal"][-1]),
        step_drop=float(step[0] / step.min()),
        added_kg=float(np.abs(h["added"]).max()),
        quiet_ms=quiet,
        last_v=float(v[-1]),
        peak_kN=float(force[peak]),
        peak_ms=float(t[peak]),
        contact_kN=float(contact.max()),
        contact_written_kN=float(written.max()),
        contact_impulse_ratio=impulse,
        momentum_kN=float(momentum.max()),
    )
    checks = dict(
        termination=report["normal_termination"],
        volume=not report["negative_volume"],
        complete=len(t) == report["cycles"] and t[-1] >= 60.04 and bool((np.diff(t) > 0).all()),
        energy=report["energy"] < 0.05,
        hourglass=report["hourglass"] < 0.1 and report["part_hourglass"] < 0.1,
        step=report["step_drop"] < 10,
        mass=report["added_kg"] < 1e-6,
        separated=quiet >= 1 and v[-1] > 0 and peak < len(t) - 1,
        force=max(abs(contact.max() / force[peak] - 1), abs(momentum.max() / force[peak] - 1)) < 0.05,
        impulse=abs(impulse - 1) < 0.01,
    )
    report["failed"] = [k for k, ok in checks.items() if not ok]
    return report


def von_mises(s):
    x, y, xy = np.moveaxis(s, -1, 0)
    return np.sqrt(np.maximum(0, x * x - x * y + y * y + 3 * xy * xy))


def rounded(x, bits=11):
    """Zero the low mantissa bits (relative error < 3e-4) so that the arrays compress."""
    raw = np.ascontiguousarray(x, "<f4").view("<u4")
    half = np.uint32(1 << (22 - bits))
    return ((raw + half) & ~np.uint32((1 << (23 - bits)) - 1)).view("<f4")


def fields(path, meta):
    """Fields on nodes [T,N,3] and elements [T,E,5], and the maxima over all solver cycles."""
    file = H3D(path)
    n, e = meta["nodes"], meta["elements"]
    part = np.array(meta["part_id"])
    u, stress, strain, last = [], [], [], {}
    for step in range(len(file.times)):
        last = {}
        for name, kind, blocks in ((a, d[8], v) for a, d, v in file.frame(step)):
            for ids, values in blocks:
                size = n if "Displacement" in name or "Contact" in name else e
                full = last.setdefault(name, {}).setdefault(
                    kind, np.full((size, values.shape[1]), np.nan, "f4")
                )
                keep = ids <= size
                full[ids[keep] - 1] = values[keep]
        last = {name: [x[k] for k in sorted(x)] for name, x in last.items()}
        u.append(last["Displacement"][0])
        # NPT=ALL lists the five layers and then the two outer layers once more.
        stress.append(np.stack([von_mises(s) for s in last["Stress"][:LAYERS]], 1))
        strain.append(np.concatenate(last["Plastic Strain"], 1))
    file.close()
    u, stress, strain = np.stack(u), np.stack(stress), np.stack(strain)
    sheet = part != RIGID
    if strain.shape != (len(u), e, LAYERS) or np.isnan(u).any() or np.isnan(strain[:, sheet]).any():
        raise ValueError("incomplete fields")
    strain[:, ~sheet] = 0
    if np.diff(strain, axis=0).min() < 0:
        raise ValueError("plastic strain decreases")
    # Stress never leaves the yield surface, and touches it in the last plastic increment. A layer
    # that has yielded therefore had its maximum at the flow stress of the final plastic strain.
    # Below yield the maximum is taken from the 0.5 ms frames and is at most 0.365 GPa.
    over = (stress - flow_stress(strain))[:, sheet].max()
    if over > 1e-3:
        raise ValueError(f"stress {over:.4f} GPa above the flow curve")
    seen = stress.max(0)
    top = np.where(strain[-1] > 0, np.maximum(flow_stress(strain[-1]), seen), seen)
    size = np.linalg.norm(last["Max_Displacement"][0], axis=1)
    slack = np.linalg.norm(u, axis=2).max(0) - size
    membrane = last["Max of Von Mises"][0][:, 0]
    if slack.max() > 1e-2 or not (size.max() > 0 and membrane[sheet].max() > 0):
        raise ValueError("TMAX output")
    arrays = dict(
        time=file.times,
        displacement=u,
        von_mises=rounded(stress),
        plastic_strain=rounded(strain),
        displacement_tmax=last["Max_Displacement"][0],
        contact_force_tmax=last["Maximum Contact Forces Over time"][0],
        von_mises_tmax=top.astype("f4"),
        von_mises_membrane_tmax=membrane,
        plastic_strain_tmax=strain[-1],
    )
    for name in ("Max_Stress", "Min_Stress", "Max_Strain", "Min_Strain"):
        arrays[name.lower()] = last[name][0]
    summary = dict(
        frames=len(u),
        displacement_tmax_mm=float(size.max()),
        von_mises_tmax_GPa=float(top[sheet].max()),
        von_mises_membrane_tmax_GPa=float(membrane[sheet].max()),
        plastic_strain_tmax=float(strain[-1].max()),
        plastic_strain_change_last_frame=float((strain[-1] - strain[-2]).max()),
        above_flow_curve_GPa=float(over),
    )
    return arrays, summary


def run(row, decks, output):
    key = row["key"]
    target = output / (key + ".json")
    if target.exists():
        return key, None
    begin = time.time()
    folder = output / "work" / key
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for suffix in (".k", ".json"):
        shutil.copy(decks / (key + suffix), folder)
    meta = json.loads((folder / (key + ".json")).read_text())
    text = engine_file((decks / (key + ".rad")).read_text())
    engine = folder / (key + "_0001.rad")
    # The starter copies the TMAX flags from the engine file into the restart and then
    # overwrites that file, so it is written before and after the starter.
    engine.write_text(text)
    tool(folder, "starter", "-i", key + ".k", "-np", "1", "-nt", "1")
    engine.write_text(text)
    tool(folder, "engine", "-i", engine.name, "-nt", "1")
    if re.search("NON-AVAILABLE|NON-EXISTENT", (folder / "engine.log").read_text("latin-1")):
        raise RuntimeError("output request refused")
    solved = time.time()
    channels = history(folder, key, meta)
    report = dict(key=key, case=row["case"], split=row["split"], deck=sha256(folder / (key + ".k")))
    report |= quality(folder, key, meta, channels)
    arrays, summary = fields(folder / (key + ".h3d"), meta)
    grid = np.minimum(np.arange(1201) * 0.05, channels["time"][-1])
    arrays["impactor"] = np.stack(
        [grid] + [np.interp(grid, channels["time"], channels[k]) for k in ("dz", "vz", "az")], 1
    )
    np.savez_compressed(folder / "result.npz", **arrays)
    (folder / "result.npz").replace(output / (key + ".npz"))
    report |= summary | dict(
        result=sha256(output / (key + ".npz")),
        solve_s=round(solved - begin),
        total_s=round(time.time() - begin),
    )
    target.write_text(json.dumps(report, indent=1))
    shutil.rmtree(folder)
    return key, report


def attempt(row, decks, output):
    try:
        return run(row, decks, output)
    except Exception as error:  # keep the other designs going; the folder stays for inspection
        return row["key"], repr(error)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("decks", type=Path, help="folder with KEY.k, KEY.json and KEY.rad")
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", nargs="*", help="train val interp extra structure")
    parser.add_argument("--only", nargs="*", help="design keys")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with SPLIT.open(newline="") as f:
        todo = [
            r
            for r in csv.DictReader(f)
            if r["case"] in ("01", "02")
            and (not args.split or r["split"] in args.split)
            and (not args.only or r["key"] in args.only)
            and not (args.output / (r["key"] + ".json")).exists()
        ]
    args.output.mkdir(parents=True, exist_ok=True)
    work = partial(attempt, decks=args.decks.resolve(), output=args.output.resolve())
    with Pool(args.jobs) as pool:
        for key, report in pool.imap_unordered(work, todo):
            if isinstance(report, str):
                print(key, report, flush=True)
            elif report:
                print(key, report["failed"] or "ok", report["total_s"], flush=True)


if __name__ == "__main__":
    main()
