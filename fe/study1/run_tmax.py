"""Solve study-1 designs with OpenCourant and keep the maxima over all solver cycles (TMAX).

The TMAX cards must be in the engine file before the starter runs, because the starter copies
the request into the restart file. Added afterwards the engine still accepts them, reports no
error and writes zeros. The starter also overwrites the engine file, hence starter, cards,
starter, cards, engine.

Every run has to pass the quality check in fe/gate.py before its maxima are written.

    OPENCOURANT=/path/to/OpenCourant python run_tmax.py OUTPUT --split test --jobs 4
"""

import argparse
import csv
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gate
from h3d import nodal_vectors
from quantities import maximum, node_set

HERE = Path(__file__).resolve().parent
INDEX = HERE.parents[1] / "conf/index.csv"
EARLY_E02 = {f"E02_{i:04d}" for i in (6, 7, 8, 10, 12, 14)}
CARDS = """
/H3D/DT
0 0.5
/H3D/NODA/DIS/TMAX
/H3D/NODA/CONT/TMAX
/H3D/SHELL/VONM/TMAX
/H3D/SHELL/TENS/STRESS/TMAX
/H3D/SHELL/TENS/STRAIN/TMAX
/H3D/SHELL/EPSP/NPT=ALL
"""


def rows(split=None, index=INDEX):
    with index.open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if split in (None, r["split"])]


def set_end_time(deck, value):
    head, tail = deck.read_text().split("*CONTROL_TERMINATION\n")
    deck.write_text(f"{head}*CONTROL_TERMINATION\n{value:10g}\n" + tail.split("\n", 1)[1])


def generate(row, folder):
    """Rebuild the deck and require every recorded parameter to be reproduced."""
    want = json.loads(row["params"])
    given = dict(want)
    module = importlib.import_module("generators." + row["example"])
    while True:
        try:
            module.generate(given, folder)
            break
        except ValueError as error:  # derived values are recorded but are not inputs
            unknown = re.search(r"Unknown parameters: \[(.*)\]", str(error))
            if not unknown:
                raise
            for name in re.findall(r"'([^']+)'", unknown[1]):
                given.pop(name)
    meta = json.loads((folder / (row["run_id"] + ".json")).read_text())
    # Six early E02 training designs were solved to 65.05 ms before the horizon rule was added.
    if meta["params"]["end_time"] != want.get("end_time") and row["run_id"] in EARLY_E02:
        set_end_time(folder / (row["run_id"] + ".k"), want["end_time"])
        meta["params"]["end_time"] = want["end_time"]
    for name, value in want.items():
        got = meta["params"].get(name)
        same = (
            got is not None and abs(got - value) <= 1e-5 * max(1, abs(value))
            if isinstance(value, (int, float))
            else got == value
        )
        if not same:
            raise ValueError(f"{row['run_id']} {name}: recorded {value}, generated {got}")
    return meta


def solver(folder, tool, name):
    root = Path(os.environ["OPENCOURANT"])
    lib = root / "extlib"
    env = dict(
        os.environ,
        RAD_CFG_PATH=str(root / "hm_cfg_files"),
        RAD_H3D_PATH=str(lib / "h3d/lib/linux64"),
        LD_LIBRARY_PATH=f"{lib / 'hm_reader/linux64'}:{lib / 'h3d/lib/linux64'}",
        OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"),
        KMP_STACKSIZE="400m",
    )
    extra = ["-np", "1", "-nt", "1"] if tool == "starter" else []
    with (folder / f"{tool}.log").open("w") as log:
        command = [str(root / f"exec/{tool}_linux64_gf"), "-i", name, *extra]
        subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def frame(path):
    """Time, displacement [N,3] and node IDs of one ANIM file."""
    tool = Path(os.environ["OPENCOURANT"]) / "exec/anim_to_vtk_linux64_gf"
    text = subprocess.run([str(tool), str(path)], capture_output=True, check=True).stdout
    count = int(re.search(rb"POINT_DATA (\d+)", text)[1])
    time = float(re.search(rb"TIME 1 1 double\s+(\S+)", text)[1])

    def numbers(tag, skip, size):
        i = text.index(tag)
        for _ in range(1 + skip):
            i = text.index(b"\n", i) + 1
        return np.array(text[i : i + size * 40].split(None, size)[:size], dtype=float)

    u = numbers(b"VECTORS Displacement", 0, 3 * count).reshape(-1, 3)
    return time, u, numbers(b"SCALARS NODE_ID", 1, count).astype(int)


def rest_mesh(deck):
    """Node IDs, coordinates and zero-based shells of the generated keyword file."""
    nodes, shells, section = [], [], ""
    with deck.open() as f:
        for line in f:
            if line[0] == "*":
                section = line.strip()
            elif line[0] != "$" and section == "*NODE":
                nodes.append([float(line[:8])] + [float(line[8 + 16 * i : 24 + 16 * i]) for i in range(3)])
            elif line[0] != "$" and section == "*ELEMENT_SHELL":
                shells.append([int(line[i : i + 8]) for i in range(0, 48, 8)])
    nodes, shells = np.array(nodes), np.array(shells)
    if not (nodes[:, 0] == np.arange(1, len(nodes) + 1)).all():
        raise ValueError("node IDs must be consecutive")
    return nodes[:, 1:], shells[:, 2:] - 1, shells[:, 1]


def run(row, output, fields=None):
    rid, ex = row["run_id"], row["run_id"][:3]
    target = output / (rid + ".json")
    if target.exists():
        return
    folder = output / "work" / rid
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    meta = generate(row, folder)
    engine = folder / f"{rid}_0001.rad"
    solver(folder, "starter", rid + ".k")
    text = engine.read_text() + CARDS
    engine.write_text(text)
    solver(folder, "starter", rid + ".k")
    engine.write_text(text)
    solver(folder, "engine", engine.name)
    log = (folder / "engine.log").read_text(errors="replace")
    if "NORMAL TERMINATION" not in log or "NON-AVAILABLE" in log:
        raise RuntimeError(f"{rid}: engine")
    with (folder / "history.log").open("w") as stream:
        tool = Path(os.environ["OPENCOURANT"]) / "exec/th_to_csv_linux64_gf"
        subprocess.run([str(tool), rid + "T01"], cwd=folder, stdout=stream, stderr=stream, check=True)
    quality = gate.crash(folder, meta)

    frames = [frame(p) for p in sorted(folder.glob(rid + "A[0-9]*")) if not p.suffix]
    order = np.argsort(frames[0][2])
    ids = frames[0][2][order]
    history = np.stack([u[order] for _, u, _ in frames])
    last, tmax, _ = nodal_vectors(folder / (rid + ".h3d"), len(ids))
    size = np.linalg.norm(tmax, axis=1)
    slack = 2e-3 * max(1, size.max())
    if abs(last - history[-1]).max() > slack:
        raise ValueError(f"{rid}: H3D and ANIM disagree")
    if (np.linalg.norm(history, axis=2).max(0) - size).max() > slack:
        raise ValueError(f"{rid}: TMAX below a saved frame")

    coords, shells, part = rest_mesh(folder / (rid + ".k"))
    own = (ids > 0) & (ids <= len(coords))
    chosen = node_set(ex, coords, shells, part, meta["parts"])
    grid = [
        int(abs(np.array([t for t, _, _ in frames]) - x).argmin()) for x in np.arange(2, frames[-1][0], 2.0)
    ]
    result = dict(
        run_id=rid,
        example=row["example"],
        maximum_tmax_mm=maximum(tmax[own], chosen),
        maximum_05ms_mm=maximum(history[:, own], chosen),
        maximum_2ms_mm=maximum(history[grid][:, own], chosen),
        quality=quality,
    )
    if fields:
        fields.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            fields / (rid + ".npz"),
            time=np.array([t for t, _, _ in frames]),
            displacement=history[:, own].astype(np.float32),
        )
    target.write_text(json.dumps(result, indent=1))
    shutil.rmtree(folder)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=Path, default=INDEX, help="design table")
    parser.add_argument("--split", default="test")
    parser.add_argument("--only", nargs="*", help="run IDs")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--fields", type=Path, help="also keep the 0.5 ms displacements in this folder")
    args = parser.parse_args()
    todo = [r for r in rows(args.split, args.index) if not args.only or r["run_id"] in args.only]
    args.output.mkdir(parents=True, exist_ok=True)
    with Pool(args.jobs) as pool:
        for _ in pool.imap_unordered(partial(run, output=args.output.resolve(), fields=args.fields), todo):
            pass


if __name__ == "__main__":
    main()
