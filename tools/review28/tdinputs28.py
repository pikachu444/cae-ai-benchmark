"""Training-only product assembly. Derive E9 constraints from each nonlinear C3D10 deck."""

import hashlib
import time
import sys
import numpy as np
import torch
from context import COMP, REP, V, rd, sha, record, dump, table, commit, now
from td_link9 import material, mesh_and_design, ChipPackage
from td_product9 import Elastic, deck_pressure

OUT = V / "out/review28/td_inputs"
DT = torch.float64


def free_dofs(text, count):
    assert text.count("*BOUNDARY") == 1 and "*STEP, NLGEOM" in text
    lines = text.split("*BOUNDARY\n")[1].split("*", 1)[0].strip().splitlines()
    assert len(lines) == 3
    free = torch.ones(count, 3, dtype=torch.bool)
    used = set()
    for line in lines:
        name, start, end, val = map(str.strip, line.split(","))
        axis = int(start) - 1
        assert (
            0 <= axis <= 2
            and start == end
            and name == f"FIX{axis}"
            and float(val) == 0.0
        )
        assert axis not in used
        used.add(axis)
        key = f"*NSET, NSET={name}\n"
        assert text.count(key) == 1
        nodes = [
            int(n)
            for n in text.split(key)[1].split("*", 1)[0].replace("\n", ",").split(",")
            if n.strip()
        ]
        assert (
            nodes
            and min(nodes) >= 1
            and max(nodes) <= count
            and len(set(nodes)) == len(nodes)
        )
        free[torch.tensor(nodes) - 1, axis] = False
    return free


def setup(ex):
    assert ex in ("E8", "E9")
    base = next((COMP / "work/stores").glob(ex + "_*"))
    meta = rd(REP / (ex + ".json"))
    assert sha(base / "index.json") == meta["index_sha256"]
    params = rd(base / "index.json")["params"]
    ids = meta["split"]["train"]
    assert len(ids) == len(set(ids)) == 180 and all(
        k.startswith(ex + "_train_") for k in ids
    )
    assert len(params) == 6
    return base, params, ids


def inputs(ex, rid, base, params):
    assert ex in ("E8", "E9") and rid.startswith(ex + "_train_")
    g, mu, xyz, conn = mesh_and_design(base, rid, params)
    x = torch.tensor(xyz)
    t = torch.tensor(conn)
    if ex == "E8":
        chip = ChipPackage()
        free = torch.ones_like(x, dtype=torch.bool)
        free.view(-1)[chip.symmetry_dofs(xyz)] = False
        tags = torch.tensor(g["mesh/elem_part"][:]).long()
        assert set(tags.tolist()) == {1, 2, 3}
        E = torch.tensor([0.0, mu[2], chip.E_nom[2], mu[4]], dtype=DT)[tags]
        nu = torch.tensor([0.0, chip.nu[1], chip.nu[2], chip.nu[3]], dtype=DT)[tags]
        thermal = (
            torch.tensor([0.0, mu[3], chip.a_nom[2], mu[5]], dtype=DT)[tags] * chip.dT
        )
        op = Elastic(x, t, free, E, nu, thermal=thermal)
        identity = hashlib.sha256(
            b"".join(a.tobytes() for a in (mu, xyz, conn, tags.numpy()))
        ).hexdigest()
    else:
        root = V / "out/E9_nlgeom_h160" / rid
        record = rd(root / "verified.json")
        file = root / "job.inp"
        assert record["split"] == "train" and record["deck"] == sha(file)
        text = file.read_text()
        free = free_dofs(text, len(x))
        nodes = np.loadtxt(
            text.split("*NODE, NSET=NALL\n")[1].split("*")[0].splitlines(),
            delimiter=",",
        )
        assert np.array_equal(nodes[:, 0], np.arange(1, len(x) + 1))
        np.testing.assert_allclose(nodes[:, 1:], xyz, rtol=0, atol=6e-6)
        x = torch.tensor(nodes[:, 1:])
        elements = np.loadtxt(
            text.split("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")[1]
            .split("*")[0]
            .splitlines(),
            delimiter=",",
            dtype=np.int64,
        )
        assert np.array_equal(
            elements[:, 0], np.arange(1, len(t) + 1)
        ) and np.array_equal(elements[:, 1:] - 1, conn)
        mat, nu = map(float, text.split("*ELASTIC\n")[1].splitlines()[0].split(","))
        np.testing.assert_allclose([mat, nu], [mu[3], 0.38], atol=1e-8)
        pressure = deck_pressure(text, t)
        np.testing.assert_allclose(
            np.unique(pressure[1].numpy()), np.sort(mu[4:]), atol=1e-10
        )
        op = Elastic(
            x,
            t,
            free,
            torch.full((len(t),), float(mu[3]), dtype=DT),
            torch.full((len(t),), nu, dtype=DT),
            pressure=pressure,
        )
        identity = record["deck"]
    lo, hi = [np.array([p[n] for p in params]) for n in ("lo", "hi")]
    point = torch.tensor((mu - lo) / (hi - lo))
    assert torch.isfinite(point).all() and point.amin() >= 0 and point.amax() <= 1
    return op, point, identity


def evaluate(ex, folder):
    base, params, ids = setup(ex)
    coords, error = material(ex, base, ids, params)
    xi = (coords - coords.amin(0)) / (coords.amax(0) - coords.amin(0))
    old = (
        V
        / "out/review9/td"
        / ("24cad2ab51" if ex == "E9" else "c65f83423d")
        / (ex + ".json")
    )
    prior = {r["case"]: r for r in rd(old)["reference_checks"]}
    data = []
    for i, k in enumerate(ids):
        if (folder / "STOP").exists():
            raise InterruptedError()
        start = time.perf_counter()
        op, point, digest = inputs(ex, k, base, params)
        f = op.residual(torch.zeros_like(op.x))
        value = float(f[op.free].norm())
        assert value > 0 and torch.isfinite(f).all() and op.dv.min() > 0
        row = dict(
            key=k,
            source=digest,
            free=int(op.free.sum()),
            volume_mm3=float(op.dv.sum()),
            initial_residual_N=value,
            min_det=float(24 * op.dv.min()),
            seconds=time.perf_counter() - start,
        )
        if k in prior:
            assert row["free"] == prior[k]["free"]
            for n in ("volume_mm3", "initial_residual_N"):
                np.testing.assert_allclose(row[n], prior[k][n], rtol=1e-8)
        data.append(row)
        if (i + 1) % 10 == 0 or i < 2:
            table(folder / (ex + ".csv"), data)
            print(now(), ex, len(data), flush=True)
    assert len(data) == 180
    torch.save(dict(xi=xi, ids=ids), folder / (ex + ".pt"))
    dump(
        folder / (ex + ".json"),
        dict(
            n=len(data),
            mapping_error_mm=error,
            checks=sha(folder / (ex + ".csv")),
            material=sha(folder / (ex + ".pt")),
            prior=sha(old),
            trained=False,
        ),
    )


if __name__ == "__main__":
    assert sys.argv[1:] == ["--check-train"] and __debug__
    torch.set_num_threads(1)
    folder = OUT / commit()[:10]
    record(
        folder,
        dict(
            split="train",
            n=180,
            inputs_only=True,
            mechanics=sha(V / "src/td_product9.py"),
            mapping=sha(V / "src/td_link9.py"),
            indices={e: sha(setup(e)[0] / "index.json") for e in ("E8", "E9")},
        ),
    )
    for ex in ("E9", "E8"):
        evaluate(ex, folder)
    dump(
        folder / "complete.json",
        dict(at=now(), checks={e: sha(folder / (e + ".json")) for e in ("E9", "E8")}),
    )
