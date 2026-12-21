from context import *
from hidennbench.impact_data import parse_deck
import common_impact as one, common_assembly as multi
import numpy as np, zarr, traceback

root = V / "out/unseen"
from contact_build import DEST, SRC, ORIGINAL, UPSTREAM

lib = DEST / "v6.so"


def validate_resume(folder, expected):
    if not folder.exists():
        return False
    if not (folder / "result.json").exists() or not (folder / "run.json").exists():
        raise RuntimeError("incomplete prior evaluation")
    if rd(folder / "run.json")["config"] != expected:
        raise RuntimeError("solver, source, time step or input changed")
    if sha(folder / "u.npz") != rd(folder / "result.json")["output_sha"]:
        raise RuntimeError("result hash mismatch")
    return True


def evaluate(q):
    if rd(V / "conf/protocol_v3.json").get("hold", True):
        raise RuntimeError("independent evaluation on hold")
    lock = rd(DEST / "lock.json")
    if (
        lock["original"] != sha(ORIGINAL)
        or lock["designs"] != rd(ORIGINAL)["designs"]
        or q not in lock["designs"]
    ):
        raise RuntimeError("design lock changed")
    k = q["id"]
    p = root / k
    d = DEST / "cases" / k
    receipt = rd(p / "receipt.json")
    if not receipt["accepted"]:
        return
    assert sha(lib) == lock["lib"] and sha(p / "reference.tar") == receipt["sha"]
    assert sha(p / (k + ".k")) == q["deck"] and sha(p / (k + ".json")) == q["json"]
    for f in [
        P(__file__),
        SRC / "impact_assembly.cpp",
        UPSTREAM / "impact_shell.cpp",
        P(one.__file__),
        P(multi.__file__),
        H / "src/hidennbench/impact_data.py",
        H / "src/hidennbench/shell_patch.py",
    ]:
        assert sha(f) == lock["settings"]["solver_src"][f.name]
    step = lock["settings"]["step_ms"]
    identity = dict(
        q=q,
        lock=sha(DEST / "lock.json"),
        so=sha(lib),
        step_ms=step,
        reference=receipt["sha"],
        sources=lock["settings"]["solver_src"],
    )
    if validate_resume(d, identity):
        return
    m = rd(p / (k + ".json"))
    a = parse_deck((p / (k + ".k")).read_bytes(), m)
    g = zarr.open_group(str(p / "reference" / (k + ".zarr")), mode="r")
    t = g["time"][:].astype(float)
    assert t[0] == 0 and np.all(np.diff(t) > 0)
    np.testing.assert_array_equal(a["quad"], g["mesh/shells"][:])
    np.testing.assert_allclose(a["x"], g["mesh/coords"][:], atol=0.00055, rtol=0)
    a.update(params=m["params"], parts=m["parts"], time=t, node_part=g["mesh/node_part"][:])
    body = ~np.isin(a["node_part"], [p["id"] for p in a["parts"] if p["rigid"]])
    record(d, identity)
    start = time.perf_counter()
    print(now(), "predict", k, flush=True)
    if k.startswith("E04"):
        b, h, tools, bc, moving = one.inputs_for_run(a)
        pred, diag = one.simulate(
            lib,
            a["x"],
            b,
            h,
            a["material"],
            tools,
            bc,
            moving,
            m["params"]["mass"],
            m["params"]["velocity"],
            t,
            step,
        )
    else:
        pred, diag = multi.compute(a, lib, step)
    duration = time.perf_counter() - start
    np.savez_compressed(d / "u.npz", pred=pred, diag=diag, time=t, body=body)
    y = g["fields/displacement"][:].astype(float)
    err = (pred - y)[1:, body]

    def peak(x):
        u = np.linalg.norm(x[:, body], axis=2).max(1)
        return dict(
            max_mm=float(max(u)), time_ms=float(t[u.argmax()]), max_neg_z_mm=float(-x[:, body, 2].min())
        )

    result = dict(
        id=k,
        rmse_mm=float(np.sqrt(np.mean(err**2))),
        sse=float((err**2).sum()),
        n=err.size,
        fe=peak(y),
        prediction=peak(pred),
        seconds=duration,
        energy_min=float(diag[1:, 8].min()),
        energy_max=float(diag[1:, 8].max()),
        output_sha=sha(d / "u.npz"),
    )
    dump(d / "result.json", result)
    print(now(), k, result, flush=True)


if __name__ == "__main__":
    raise SystemExit("No automatic evaluation. Await review of the new lock.")
