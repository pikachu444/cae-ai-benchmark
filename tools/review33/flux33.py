"""Measure the conservative surface gradient before freezing a production configuration."""

import components33 as driver
from components33 import C, reference, np, sha, record, dump, now, commit, HA, SOL
from hidennbench.solvers import edge_gradient
from hidennbench.shell_patch import derivatives
from physics33 import FLAGS
import subprocess

D = C / "flux"
APPROVED = tuple(f for f in FLAGS if f != "-DHIDENN_WELD_SPIN")


def constant(fn):
    x = np.array([[i, j, 0.0] for j in range(5) for i in range(9)])
    q = np.array([[k, k + 1, k + 10, k + 9] for k in range(36) if k % 9 != 8])
    p, i, g, a = fn(x, q)
    f = np.bincount(i, weights=g[:, 0] * np.repeat(a, np.diff(p)))
    return float(abs(f[(x[:, 0] > 0) & (x[:, 0] < 8)]).max())


def run():
    lib = D / "driver.so"
    record(
        D,
        dict(
            solver=commit(HA),
            gradient=sha(edge_gradient.__file__),
            driver=sha(driver.SRC),
            options=APPROVED,
            steps=[0.00013, 0.000065],
        ),
    )
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I",
            str(SOL),
            *APPROVED,
            str(driver.SRC),
            "-o",
            str(lib),
        ],
        check=True,
    )
    before, after = constant(derivatives), constant(edge_gradient.derivatives)
    driver.derivatives = edge_gradient.derivatives
    results = {}
    for case in ("tube", "weld", "spin", "spin4", "stretch", "tri", "bounce"):
        oc, digest = reference(case)
        u = driver.compute(case, lib, oc[:, 0], 0.00013)
        metric, ref, v = driver.summarize(case, oc, u)
        data = dict(
            ref=ref[-1],
            metric=metric,
            model=v[-1],
            energy=u[-1, 1],
            oc_energy=oc[-1, 1],
            input=digest,
        )
        if case in ("tube", "weld"):
            half = driver.compute(case, lib, oc[:, 0], 0.000065)
            data["half"] = driver.summarize(case, oc, half)[2][-1]
        np.savez_compressed(D / (case + ".npz"), oc=oc, model=u)
        results[case] = data
    dump(
        D / "finished.json",
        dict(at=now(), before=before, after=after, results=results, lib=sha(lib)),
    )


if __name__ == "__main__":
    run()
