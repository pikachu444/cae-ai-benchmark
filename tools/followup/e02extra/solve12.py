"""Solve the 12 extra small-angle E02 designs and store them for pack38.py.

Same deck, TMAX cards and starter/engine order as fe/study1/run_tmax.py. That script deletes the
native output, so this one converts it first with the study's own contact-ke-v2 gate and converter.
A design is finished when stores/<id>.zarr/.verified exists. No training, no Kaggle, x86 only: emulated on this ARM server one design takes about 7 hours, so run it on a Kaggle CPU.

    nice -n 19 python solve12.py E02_0202 ...   (default: all 12)
"""
import csv, json, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(os.environ.get("E02_HOME", Path(__file__).resolve().parent))
REF = Path(os.environ.get("E02_REF", HERE.parents[1] / "Phase02/pilot_010209/ref"))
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
CHECK = ("t_stop", "t_ke_1pct", "energy_error", "rim_clearance_mm")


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
    peak = maximum(tmax[own], node_set("E02", coords, shells, part, meta["parts"]))

    convert(folder, store, split="train", qc=q)
    proof = verify(folder, store)
    recorded = {k: float(row[k]) for k in CHECK}
    result = dict(run_id=rid, maximum_tmax_mm=peak, timing=timing, proof=proof, qc=q, recorded=recorded,
                  recorded_tmax=EXPECT[rid])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / (rid + ".json")).write_text(json.dumps(result, indent=1))
    (store / ".verified").write_text(json.dumps(proof))
    shutil.rmtree(folder)
    print(time.strftime("%F %T"), rid, "ok", timing["total_s"], "s TMAX", round(peak, 2), "recorded", EXPECT[rid],
          {k: (round(q[k], 4), round(recorded[k], 4)) for k in CHECK}, flush=True)


with (HERE / "fe/study1/extra_e02_index.csv").open(encoding="utf-8-sig") as f:
    ROWS = list(csv.DictReader(f))
with (HERE / "fe/study1/extra_e02_results.csv").open() as f:
    EXPECT = {r["run_id"]: float(r["maximum_tmax_mm"]) for r in csv.DictReader(f)}

def attempt(row):
    try:
        solve(row)
    except Exception:
        print(time.strftime("%F %T"), row["run_id"], "FAILED\n" + traceback.format_exc(), flush=True)


if __name__ == "__main__":
    wanted = sys.argv[1:] or [r["run_id"] for r in ROWS]
    STORES.mkdir(exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(os.environ.get("E02_JOBS", 1)), max_tasks_per_child=1) as pool:
        list(pool.map(attempt, [r for r in ROWS if r["run_id"] in wanted]))
