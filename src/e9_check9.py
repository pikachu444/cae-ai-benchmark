"""Read-only check of 240 nonlinear FE receipts and the held-out static POD prediction file."""

from context import V, REP, rows, rd, sha
import numpy as np


def check():
    base = V / "out/E9_nlgeom_h160"
    dest = V / "out/E9_new_reference"
    cases = rows(base / "index.csv")
    split = rd(REP / "E9.json")["split"]
    fixed = {case: part for part in ("train", "val", "test") for case in split[part]}
    assert [len(split[k]) for k in ("train", "val", "test")] == [180, 20, 40]
    assert len(fixed) == len(cases) == 240
    assert {r["case"]: r["split"] for r in cases} == fixed
    assert rd(base / "complete.json")["sha"] == sha(base / "index.csv")
    manifest = rd(dest / "manifest.json")
    assert manifest["split"] == split
    for item in cases:
        name = item["case"]
        folder = base / name
        meta = rd(folder / "verified.json")
        params = rd(folder / "run.json")["config"]
        assert params["case"] == name and params["h"] == 1.6 and params["nlgeom"]
        assert (
            item["sha"]
            == manifest["hashes"][name]
            == meta["sha"]
            == sha(folder / "u.npz")
        )
        assert item["deck"] == meta["deck"] == sha(folder / "job.inp")
    print("FE checks", len(cases), "reused", sum(r["reused"] == "True" for r in cases))
    folder = dest / "pod180"
    cfg = rd(folder / "run.json")["config"]
    assert cfg["train"] == split["train"] and cfg["test"] == split["test"]
    assert cfg["source"] == sha(dest / "manifest.json")
    metrics = rd(folder / "metrics.json")
    assert sha(folder / "test.npz") == metrics["sha"]
    report = rows(folder / "cases.csv")
    with np.load(folder / "test.npz", allow_pickle=False) as saved:
        assert saved["ids"].tolist() == split["test"] == [r["case"] for r in report]
        free, z = saved["free"], int(saved["iz"].item())
        assert free[z] == 21064 * 3 + 2 and len(np.unique(free)) == len(free)
        target = []
        for rid in split["test"]:
            with np.load(base / rid / "u.npz") as ref:
                target.append(ref["u"].ravel()[free].astype("f4"))
        target = np.stack(target).astype("f8")
        np.testing.assert_array_equal(target, saved["truth"])
        delta = saved["pred"] - target
    rel = 100 * np.sqrt(np.sum(delta**2, axis=1) / np.sum(target**2, axis=1))
    err = 1000 * delta[:, z]
    for key, values in (("rel_pct", rel), ("qoi_error_um", err)):
        np.testing.assert_allclose(
            [float(s[key]) for s in report], values, rtol=1e-10, atol=1e-10
        )
    # A posteriori diagnosis only. Neither projection nor labels enter the interpolator.
    k = int(np.argmax(rel))
    with np.load(folder / "model.npz", allow_pickle=False) as model:
        basis = model["basis"]
        assert len(basis) == metrics["rank"]
        np.testing.assert_allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-10)
        truth = target[k]
        prediction = truth + delta[k]
        projected = (truth @ basis.T) @ basis
        residual = projected - truth
        interpolation = prediction - projected
        np.testing.assert_allclose(
            delta[k] @ delta[k],
            residual @ residual + interpolation @ interpolation,
            rtol=1e-10,
        )
        scale = 100 / np.linalg.norm(truth)
        print(
            "median relative L2 %",
            np.median(rel),
            "max case",
            split["test"][k],
            "POD projection %",
            np.linalg.norm(residual) * scale,
            "coefficient interpolation %",
            np.linalg.norm(interpolation) * scale,
            "probe z mm (truth, prediction)",
            truth[z],
            prediction[z],
        )
    draws = np.random.default_rng(7842).integers(40, size=(5000, 40))
    for key, values in (("rel_pct", rel), ("mae_um", abs(err))):
        low, high = np.percentile(np.mean(values[draws], axis=1), [2.5, 97.5])
        np.testing.assert_allclose(
            [metrics[key][k] for k in ("v", "lo", "hi")],
            [np.mean(values), low, high],
            rtol=1e-10,
            atol=1e-10,
        )
        print(
            key,
            np.mean(values),
            low,
            high,
            "max",
            np.max(values),
            split["test"][int(np.argmax(values))],
        )
    print(
        "POD rank",
        metrics["rank"],
        "fit s",
        metrics["fit_cpu_s"],
        "infer ms/case",
        metrics["infer_ms"],
    )


if __name__ == "__main__":
    check()
