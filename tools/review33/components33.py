"""Drive small shell paths at actual OpenCourant output times."""

from pathlib import Path
import ctypes as ct, subprocess, sys
import numpy as np
from context import V, rd, sha, record, commit, table, dump, now
from coupon33 import ROOT, HA, tube, MAT
from hidennbench.shell_patch import derivatives

SOL = HA / "src/hidennbench/solvers"
SRC = Path(__file__).with_suffix(".cpp")
C = ROOT.parent / "components"


def reference(name):
    d = (
        ROOT
        / ("b" if name.startswith("mass") or name in ("spin2", "spin4") else "a")
        / name
    )
    assert (
        rd(d / "outcome.json")["normal"]
        and sha(d / "probe.k") == rd(d / "run.json")["config"]["deck"]
    )
    return np.loadtxt(d / "probeT01.csv", delimiter=",", skiprows=1), sha(
        d / "probeT01.csv"
    )


def domain(case):
    x = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
    q = np.array([[0, 1, 2, 3]], np.int32)
    if case in ["tri", "spin"]:
        x = x[:3]
        q[0, -1] = 2
    if case == "spin4":
        x[2, 0] = 7.0
    if case == "bend":
        x = np.vstack([x, [[20, 0, 0], [20, 10, 0]]])
        q = np.vstack([q, [1, 4, 5, 2]])
    if case in ("weld", "free"):
        x = np.vstack([x, x + [0, 0, 1]])
        q = np.vstack([q, q + 4])
    if case == "tube":
        x, q = tube()
    fixed = np.zeros(len(x), np.int32)
    if case == "tube":
        fixed[:16] = fixed[-16:] = 1
    if case in ("weld", "free"):
        fixed[[1, 2, 5, 6]] = 1
    if case == "bounce":
        fixed[:] = 1
    p, i, g, A = derivatives(x, q)
    if case == "bend":
        # Keep the patch on its own side of the artificial hinge.
        i = q.ravel()
        p = np.array([0, 4, 8])
        g = np.tile(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) / 20, (2, 1))
    return (
        x,
        *[np.ascontiguousarray(a, dtype=np.int32) for a in (q, p, i, fixed)],
        np.ascontiguousarray(g),
        A,
        np.ones(len(q)),
        np.array(MAT, float),
    )


def compute(case, lib, times, step):
    modes = {
        "spin": 0,
        "spin4": 0,
        "stretch": 1,
        "tri": 1,
        "bend": 2,
        "bounce": 3,
        "free": 4,
        "weld": 5,
        "tube": 6,
    }
    a = domain(case)
    times = np.ascontiguousarray(times, dtype=float)
    out = np.zeros((len(times), 12))
    fn = ct.CDLL(str(lib.resolve())).probe33
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = (
        [ct.c_int] * 3 + [dp] + [ip] * 4 + [dp] * 4 + [ct.c_int, dp, ct.c_double, dp]
    )
    rc = fn(modes[case], len(a[0]), len(a[1]), *a, len(times), times, step, out)
    if rc != 0:
        raise ArithmeticError(f"{case} failed at frame {rc}")
    return out


def summarize(case, oc, u):
    if case == "bounce":
        # Final Z velocity at first node of rigid platen divided by inbound speed.
        return "restitution", oc[:, 113] / 5, u[:, 6] / 5
    if case in ("free", "weld"):
        return "sheet1_node1_dz_mm", oc[:, 35], u[:, 4]
    if case == "tube":
        return "mid_radius_change_mm", oc[:, 48], u[:, 5]
    return "internal_J", oc[:, 1], u[:, 1]


def run(tag, options):
    d = C / tag
    ds = ["spin", "stretch", "tri", "bend", "free", "weld", "tube", "bounce"]
    ds = ["spin4"] if tag == "skew" else ds + ["spin4"]
    refs = {
        k: reference(k)
        for k in ds + ["spin2", "bend3", "bend7", "mass1", "mass2", "mass3"]
    }
    flags = ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", *options]
    record(
        d,
        dict(
            solver=commit(HA),
            source=sha(SRC),
            refs={k: v[1] for k, v in refs.items()},
            flags=flags,
            steps=[0.00013, 0.000065],
            assembly=sha(SOL / "impact_assembly.cpp"),
            shell=sha(SOL / "impact_shell.cpp"),
        ),
    )
    lib = d / "driver.so"
    subprocess.run([*flags, "-I", str(SOL), str(SRC), "-o", str(lib)], check=True)
    items = []
    for case in ds:
        oc = refs[case][0]
        u, v = [compute(case, lib, oc[:, 0], h) for h in [0.00013, 0.000065]]
        metric, a, b = summarize(case, oc, u)
        half = summarize(case, oc, v)[2]
        np.savez_compressed(d / (case + ".npz"), oc=oc, model=u, half=v)
        items.append(
            dict(
                case=case,
                metric=metric,
                last_ms=oc[-1, 0],
                oc=a[-1],
                model=b[-1],
                half=half[-1],
                ref_peak=abs(a).max(),
                model_peak=abs(b).max(),
                max_dt_delta=abs(half - b).max(),
                oc_mass=oc[0, 6],
                model_mass=u[0, 0],
                min_oc_dt=oc[:, 7].min(),
                oc_energy=oc[-1, 1],
                model_energy=u[-1, 1],
            )
        )
        table(d / "scalars.csv", items)
    if tag == "skew":
        dump(d / "finished.json", dict(at=now(), sha=sha(d / "scalars.csv")))
        return
    tri = np.load(d / "tri.npz")["model"]
    aux = dict(
        triangle_masses=tri[0, 8:11].tolist(),
        oc_masses=[refs["mass" + str(i)][0][0, 5] for i in (1, 2, 3)],
        oc_bending_J=[refs[name][0][-1, 1] for name in ("bend3", "bend", "bend7")],
        oc_spin_J=[np.max(refs[name][0][:, 1]) for name in ("spin", "spin2")],
    )
    dump(d / "finished.json", dict(**aux, at=now(), sha=sha(d / "scalars.csv")))


if __name__ == "__main__":
    assert __debug__
    run(sys.argv[1], sys.argv[2:])
