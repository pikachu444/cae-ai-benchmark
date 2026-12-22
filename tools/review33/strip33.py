"""Isolate gradient averaging on the cylinder. The local Q4 arm is diagnostic only."""

from components33 import C, domain, compute, reference, np, sha, record, dump, now
import components33 as driver
from hidennbench.shell_patch import derivatives


def individual(name):
    if name != "tube":
        raise ValueError(name)
    x, q, _, _, fixed, _, *rest = domain(name)
    piece = [derivatives(x, q[j : j + 1]) for j in range(len(q))]
    offsets = np.r_[0, np.cumsum([len(r[1]) for r in piece])].astype(np.int32)
    return (
        x,
        q,
        offsets,
        np.concatenate([r[1] for r in piece]),
        fixed,
        np.concatenate([r[2] for r in piece]),
        *rest,
    )


def main():
    lib = C / "corrected" / "driver.so"
    oc, digest = reference("tube")
    d = C / "local"
    record(
        d,
        dict(
            driver=sha(lib),
            operator=sha(driver.__file__),
            reference=digest,
            steps=[0.00013, 0.000065],
            method="one cell per patch for diagnostic purposes only",
        ),
    )
    driver.domain = individual
    u, v = [compute("tube", lib, oc[:, 0], dt) for dt in [0.00013, 0.000065]]
    np.savez_compressed(d / "tube.npz", u=u, half=v)
    dump(
        d / "done.json",
        dict(
            input=sha(d / "tube.npz"),
            last_ms=oc[-1, 0],
            oc_J=oc[-1, 1],
            local_J=u[-1, 1],
            oc_mm=oc[-1, 48],
            local_mm=u[-1, 5],
            half_mm=v[-1, 5],
            at=now(),
        ),
    )


if __name__ == "__main__":
    main()
