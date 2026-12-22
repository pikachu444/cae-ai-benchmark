"""Small prescribed paths in mm, kg, ms, kN. No full design response enters."""

from pathlib import Path
import os, sys, subprocess, math, re, time
import numpy as np
from context import V, record, sha, dump, rd, now, commit

HA = Path.home() / "projects/repos/hidenn-ai"
sys.path.insert(0, str(HA / "src"))
from hidennbench.references import opencourant as oc

ROOT = V / "out/review33/coupons"
EX = Path.home() / "tools/opencourant/OpenCourant/exec"
CASES = (
    "stretch",
    "bend",
    "bend3",
    "bend7",
    "spin",
    "tri",
    "weld",
    "free",
    "tube",
    "bounce",
    "mass1",
    "mass2",
    "mass3",
    "spin2",
    "spin4",
)
MAT = [
    7.85e-6,
    210,
    0.3,
    0,
    0.01,
    0.03,
    0.06,
    0.1,
    0.16,
    0.3,
    0.6,
    0.365,
    0.43,
    0.495,
    0.55,
    0.6,
    0.665,
    0.735,
    0.82,
]


def row(*args, width=10):
    items = [str(a) if isinstance(a, (int, str)) else f"{a:.7g}" for a in args]
    assert max(map(len, items)) <= width
    return "".join(s.rjust(width) for s in items) + "\n"


def nodeset(key, nodes):
    return (
        "*SET_NODE_LIST\n"
        + row(key)
        + "".join(row(*nodes[i : i + 8]) for i in range(0, len(nodes), 8))
    )


def tube():
    # 16 circumferential by 6 axial cells, one deterministic symmetric imperfection.
    x, q = [], []
    for j in range(7):
        radius = 15.0 - (0.15 if j == 3 else 0)
        for i in range(16):
            a = 2 * np.pi * i / 16
            x.append((radius * np.cos(a), radius * np.sin(a), j * 5.0))
            if j < 6:
                a0, b0 = 16 * j + i, 16 * j + (i + 1) % 16
                q.append((a0, b0, b0 + 16, a0 + 16))
    return np.array(x), np.array(q, int)


def problem(case):
    if case not in CASES:
        raise ValueError(case)
    end = dict(tube=0.3, bounce=0.4, weld=0.12, free=0.12).get(case, 0.2)
    xy = [(0, 0), (10, 0), (10, 10), (0, 10)]
    x = [(a, b, 0.0) for a, b in xy]
    cells = [(1, 1, 2, 3, 4)]
    if case == "spin4":
        x[2] = (7.0, 10.0, 0.0)
    if case in ("spin", "tri", "spin2") or case.startswith("mass"):
        x = x[:3]
        cells = [(1, 1, 2, 3, 3)]
    if case in ("weld", "free"):
        x += [(a, b, 1.0) for a, b in xy]
        cells.append((1, 5, 6, 7, 8))
    if case == "tube":
        points, conn = tube()
        x = points.tolist()
        cells = [(1, *(c + 1)) for c in conn]
    if case == "bounce":
        x += [(a * 2 - 5, b * 2 - 5, 1.5) for a, b in xy]
        cells += [(2, 5, 6, 7, 8)]
    nip = {"bend3": 3, "bend7": 7}.get(case, 5)
    s = "*KEYWORD\n*TITLE\ncomponent " + case + "\n*CONTROL_TERMINATION\n" + row(end)
    for name in ("GLSTAT", "MATSUM", "NODOUT", "BINARY_D3PLOT"):
        s += "*DATABASE_" + name + "\n" + row(end / 20)
    watch = (
        [1, 2, 3]
        if len(x) == 3
        else ([1, 49, 97] if case == "tube" else list(range(1, min(len(x), 8) + 1)))
    )
    s += "*DATABASE_HISTORY_NODE\n" + row(*watch)
    s += (
        "*PART\nstrip\n"
        + row(1, 1, 1)
        + "*SECTION_SHELL\n"
        + row(1, 2, 0.833333, nip)
        + row(1, 1, 1, 1)
    )
    s += "*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + row(1, *MAT[:3], MAT[11], 0, 0, 0)
    s += row(0, 0, 0, 0, 0) + row(*MAT[3:11]) + row(*MAT[11:])
    if case == "bounce":
        s += (
            "*PART\nplaten\n"
            + row(2, 2, 2)
            + "*SECTION_SHELL\n"
            + row(2, 2, 0.833333, 5)
            + row(1, 1, 1, 1)
        )
        s += "*MAT_RIGID\n" + row(2, 7.85e-6, 210, 0.3) + row(1, 4, 7) + row(0)
    s += "*NODE\n" + "".join(
        f"{i:8d}{a:16.10f}{b:16.10f}{c:16.10f}\n" for i, (a, b, c) in enumerate(x, 1)
    )
    s += "*ELEMENT_SHELL\n" + "".join(
        row(i, *c, width=8) for i, c in enumerate(cells, 1)
    )

    def fix(nodes, flags):
        return "".join(
            "*BOUNDARY_SPC_NODE\n" + row(i, 0, *map(int, flags)) for i in nodes
        )

    def path(key, nodes, dof, value):
        return (
            nodeset(key, nodes)
            + "*DEFINE_CURVE\n"
            + row(key)
            + row(0, 0, width=20)
            + row(end, value, width=20)
            + "*BOUNDARY_PRESCRIBED_MOTION_SET\n"
            + row(key, dof, 2, key, 1.0)
        )

    if case == "stretch":
        s += fix([1, 4], "111111") + fix([2, 3], "011111") + path(11, [2, 3], 1, 0.1)
    if case.startswith("bend"):
        # Rotation about y. The mid-plane stays fixed, theta_y = +/- 0.10.
        s += (
            fix([1, 2, 3, 4], "111101")
            + path(11, [1, 4], 6, -0.1)
            + path(12, [2, 3], 6, 0.1)
        )
    if case == "tri":
        s += fix([1], "111111") + fix([2, 3], "011111") + path(11, [2, 3], 1, 0.1)
    if case.startswith("mass"):
        s += (
            nodeset(17, [int(case[-1])])
            + "*INITIAL_VELOCITY\n"
            + row(17)
            + row(0, 0, 1)
        )
    if case in ("spin", "spin2", "spin4"):
        # All 3 nodes follow the same rigid rotation about z. Chord error O(dtheta^2).
        s += fix(range(1, len(x) + 1), "001110")
        for i, (a, b, _) in enumerate(x, 1):
            s += nodeset(10 + i, [i])
            for dof in (1, 2):
                l = 100 * i + dof
                s += "*DEFINE_CURVE\n" + row(l)
                for f in np.linspace(0, 1, 401 if case == "spin2" else 201):
                    theta = f * math.pi / 2
                    val = (
                        a * (math.cos(theta) - 1) - b * math.sin(theta),
                        a * math.sin(theta) + b * (math.cos(theta) - 1),
                    )[dof - 1]
                    s += row(f * end, val, width=20)
                s += "*BOUNDARY_PRESCRIBED_MOTION_SET\n" + row(10 + i, dof, 2, l, 1.0)
    if case in ("free", "weld"):
        # Initial bending pulse on upper sheet. Pair 1-5 on the rotation axis.
        s += fix([2, 3, 6, 7], "111111")
        s += nodeset(16, [8]) + "*INITIAL_VELOCITY\n" + row(16) + row(0, 0, 5)
        if case == "weld":
            s += (
                nodeset(101, [1, 5])
                + "*CONSTRAINED_NODAL_RIGID_BODY\n"
                + row(101, 0, 101, 0)
            )
    if case == "tube":
        top = list(range(97, 113))
        s += fix(range(1, 17), "111111") + fix(top, "110111") + path(11, top, 3, -3.0)
    if case == "bounce":
        s += fix([1, 2, 3, 4], "111111") + nodeset(11, [5, 6, 7, 8])
        s += "*INITIAL_VELOCITY\n" + row(11) + row(0, 0, -5)
        s += "*SET_PART_LIST\n" + row(12) + row(1)
        s += (
            "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n"
            + row(12, 2, 2, 3)
            + row(0, 0)
            + row(1, 1, 0, 0, 1, 1, 1, 1)
        )
    return s + "*END\n"


def launch(case, rev):
    target = ROOT / rev / case
    if target.exists() or (ROOT.parent / "STOP").exists():
        raise RuntimeError("occupied or stopped")
    assert len(list(ROOT.glob("*/*/run.json"))) < 32
    stage = problem(case)
    os.environ["OPENCOURANT_HOME"] = str(
        Path.home() / "tools/opencourant/OpenCourant-qemu"
    )
    target.mkdir(parents=True)
    deck = target / "probe.k"
    deck.write_text(stage)
    record(
        target,
        dict(
            deck=sha(deck),
            name=case,
            package=commit(HA),
            threads=1,
            executables={
                name: sha(EX / (name + "_linux64_gf"))
                for name in ["starter", "engine", "th_to_csv"]
            },
        ),
    )
    t = time.monotonic()
    try:
        result = oc.run(deck, target, nt=1, timeout=85)
        if result.ok:
            subprocess.run(
                [str(oc.home() / "exec/th_to_csv_linux64_gf"), "probeT01"],
                cwd=target,
                env=oc._env(1),
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=8,
            )
        outcome = dict(
            normal=result.ok, errors=result.starter_errors, frames=len(result.anim)
        )
    except Exception as err:
        outcome = dict(normal=False, reason=str(err))
    outcome.update(seconds=time.monotonic() - t, at=now())
    dump(target / "outcome.json", outcome)
    print(case, outcome, flush=True)


if __name__ == "__main__":
    assert __debug__
    for case in sys.argv[2:]:
        launch(case, sys.argv[1])
