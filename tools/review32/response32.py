"""Audit kinematics and stabilization from saved fields; no new integration or fitting."""

import sys
import numpy as np
from body32 import field, measure, BASE, dynamic, D
from context import rows, table, record, sha, rd, now, dump


def stabilization(u, q, t, shear):
    """Elastic part of the shell code's hourglass term, in kN mm."""
    warp = u[:, q[:, 0]] - u[:, q[:, 1]] + u[:, q[:, 2]] - u[:, q[:, 3]]
    return 0.003 * shear * (np.sum(warp**2, axis=2) @ t)


def peak(values):
    i = int(np.argmin(values))
    return -float(values[i]), 0.5 * i


def analyze(item, root):
    key = item["key"]
    assert item["state"] == "complete"
    row = next(r for r in rows(BASE / "out/verified.csv") if r["key"] == key)
    assert row["split"] == "train"
    a, _ = dynamic(row)
    code = a["node_part"]
    idx = code == 2
    assert all(not p["rigid"] or p["id"] == 2 for p in a["parts"])
    prediction = root / (key + ".npz")
    assert sha(prediction) == item["result"]
    reference = BASE / "out/field10" / (key + ".npz")
    assert sha(reference) == item["ref"]
    with np.load(prediction) as z, np.load(reference) as r:
        assert np.array_equal(z["times"][:-1], r["ts"])
        u = z["u"][:-1]
        truth = r["displacement"]
    zc = u[:, idx, 2].mean(1)
    zo = truth[:, idx, 2].mean(1)
    assert np.ptp(zo) > 0 and np.ptp(zc) > 0
    dc, tc = peak(zc)
    do, to = peak(zo)
    errors = [
        measure(truth[start:stop, ~idx], u[start:stop, ~idx])
        for start, stop in ((1, 21), (21, 61), (61, 121))
    ]
    m = a["part"] != 2
    q = a["quad"][m]
    t = a["thick"][m]
    tri = np.any(q == np.roll(q, 1, axis=1), axis=1)
    shear = a["material"][1] / (2 * (1 + a["material"][2]))
    E0 = 0.5 * a["params"]["mass"] * a["params"]["velocity"] ** 2
    hg = stabilization(u, q, t, shear)
    hgtri = stabilization(u, q[tri], t[tri], shear)
    # A rigid 90-degree in-plane rotation must cost no strain energy on free shells.
    rot = np.array([[0.0, -1, 0], [1.0, 0, 0], [0, 0, 1]])
    motion = (a["x"] @ rot.T - a["x"])[None]
    rigid = stabilization(motion, q, t, shear)
    return dict(
        key=key,
        platen_c_mm=dc,
        platen_o_mm=do,
        peak_c_ms=tc,
        peak_o_ms=to,
        platen_10_abs_mm=float(abs(zc[20] - zo[20])),
        platen_60_abs_mm=float(abs(zc[-1] - zo[-1])),
        **{
            "rmse_" + s + "_mm": r["rmse_mm"]
            for s, r in zip(("0_10", "10_30", "30_60"), errors, strict=True)
        },
        hg_peak_over_initial_pct=float(100 * hg.max() / E0),
        tri_hg_peak_pct=float(100 * hgtri.max() / E0),
        rot90_J=float(rigid[0]),
        initial_J=E0,
    )


def main():
    folder = D.parent / "response"
    folder.mkdir(exist_ok=True)
    if not (folder / "run.json").exists():
        record(
            folder,
            dict(
                source="same 0.5 ms displacement frames",
                intervals_ms=[0, 10, 30, 60],
                quantity="platen mean displacement, never a force peak",
            ),
        )
    result = []
    for ex in ["01", "02"]:
        root = D / "contact" / ex
        if (root / "results.csv").exists():
            for item in rows(root / "results.csv"):
                if item["state"] == "complete":
                    result.append(analyze(item, root))
    if result:
        table(folder / "times.csv", result)
    print(now(), len(result))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--fields"]
    main()
