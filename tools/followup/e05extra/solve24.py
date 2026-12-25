"""Solve the 24 extra thick E05 designs, after repeating E05_0003 of the first batch.

Same steps as e02extra/solve12.py: generator deck, starter, TMAX cards, starter, cards, engine, then
the contact-ke-v2 gate, the TMAX check and the converter. The repeat is there to be compared with
the notebook's own result. x86 only, runs on a Kaggle CPU.
"""
import csv, json, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(os.environ.get("E05_HOME", Path(__file__).resolve().parent))
REF = Path(os.environ.get("E05_REF", HERE.parents[1] / "Phase02/pilot_010209/ref"))
os.environ.setdefault("OPENCOURANT", str(Path.home() / "tools/opencourant/OpenCourant-qemu"))
sys.path[:0] = [str(HERE / "fe/study1"), str(REF)]
import numpy as np
import run_tmax as T
from h3d import nodal_vectors
from quantities import maximum, node_set
from history import export_history
from qc import evaluate
from to_zarr import convert, verify

TOOLS = Path(os.environ["OPENCOURANT"]) / "exec"
STORES, WORK, RESULTS = HERE / "stores", HERE / "work", HERE / "results"
REPEAT = "E05_0003"
CHECK = ("t_stop", "energy_error", "hg_ratio", "dt_drop", "part_he_ratio")


def solve(row):
    rid = row["run_id"]
    store = STORES / (rid + ".zarr")
    if (store / ".verified").exists():
        return
    folder = WORK / rid
    for old in (folder, store):
        shutil.rmtree(old, ignore_errors=True)
    folder.mkdir(parents=True)
    start = time.monotonic()
    meta = T.generate(row, folder)
    engine = folder / f"{rid}_0001.rad"
    T.solver(folder, "starter", rid + ".k")
    text = engine.read_text() + T.CARDS
    engine.write_text(text)
    T.solver(folder, "starter", rid + ".k")
    engine.write_text(text)
    begun = time.monotonic()
    T.solver(folder, "engine", engine.name)
    done = time.monotonic()
    if "NON-AVAILABLE" in (folder / "engine.log").read_text(errors="replace"):
        raise RuntimeError("TMAX request refused")
    with (folder / "th.log").open("w") as log:
        subprocess.run([TOOLS / "th_to_csv_linux64_gf", rid + "T01"], cwd=folder, stdout=log, stderr=log, check=True)
    raw = sorted(p for p in folder.glob(rid + "A[0-9][0-9][0-9]") if not p.suffix)
    for p in raw:
        with p.with_name(p.name + ".vtk").open("wb") as out:
            subprocess.run([TOOLS / "anim_to_vtk_linux64_gf", p.name], cwd=folder, stdout=out, check=True)
    timing = dict(engine_s=round(done - begun, 1), total_s=round(time.monotonic() - start, 1),
                  version=re.search(r"CommitID: (\w+)", (folder / f"{rid}_0000.out").read_text(errors="replace"))[1][:12], host=os.uname().machine, vtk_files=len(raw))
    (folder / "timing.json").write_text(json.dumps(timing))
    export_history(folder / (rid + ".k"), meta)
    q = evaluate(folder)
    if not q["passed"]:
        raise ValueError(q["reason"])

    frames = [T.frame(p) for p in raw]
    order = np.argsort(frames[0][2])
    ids = frames[0][2][order]
    history = np.stack([u[order] for _, u, _ in frames])
    last, tmax, _ = nodal_vectors(folder / (rid + ".h3d"), len(ids))
    size = np.linalg.norm(tmax, axis=1)
    slack = 2e-3 * max(1, size.max())
    if abs(last - history[-1]).max() > slack or (np.linalg.norm(history, axis=2).max(0) - size).max() > slack:
        raise ValueError("TMAX and ANIM disagree")
    coords, shells, part = T.rest_mesh(folder / (rid + ".k"))
    own = (ids > 0) & (ids <= len(coords))
    peak = maximum(tmax[own], node_set("E05", coords, shells, part, meta["parts"]))

    convert(folder, store, split="train", qc=q)
    proof = verify(folder, store)
    recorded = {k: float(row[k]) for k in CHECK} if row.get("t_stop") else {}
    result = dict(run_id=rid, maximum_tmax_mm=peak, timing=timing, proof=proof, qc=q, recorded=recorded, params=meta["params"],
                  nodes=meta["nodes"], elements=meta["elements"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / (rid + ".json")).write_text(json.dumps(result, indent=1))
    (store / ".verified").write_text(json.dumps(proof))
    shutil.rmtree(folder)
    print(time.strftime("%F %T"), rid, "ok", timing["total_s"], "s TMAX", round(peak, 2), {k: (q[k], recorded.get(k)) for k in CHECK}, flush=True)


with (HERE / "extra_e05_index.csv").open() as f:
    ROWS = list(csv.DictReader(f))
ROWS = [r for r in T.rows("train") if r["run_id"] == REPEAT] + ROWS
assert len(ROWS) == 25


def attempt(row):
    try:
        solve(row)
    except Exception:
        print(time.strftime("%F %T"), row["run_id"], "FAILED\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    wanted = sys.argv[1:] or [r["run_id"] for r in ROWS]
    STORES.mkdir(exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(os.environ.get("E05_JOBS", 1)), max_tasks_per_child=1) as pool:
        list(pool.map(attempt, [r for r in ROWS if r["run_id"] in wanted]))
