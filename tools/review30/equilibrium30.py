"""Free-DOF equilibrium check on the train split only. Forces in N, displacement in mm."""

import sys, time
import numpy as np
import torch
import zarr
from context import V, now, commit, record, rd, rows, dump, table, sha
from tdinputs28 import setup, inputs
from tdjoint28 import RUN, CHECK, VectorTD, guard

OLD = RUN / "d781186201"
D = V / "out/review30"
OUT = D / "equilibrium"
R_TOL, U_TOL = 0.01, 0.001


def stop():
    guard()
    if (D / "STOP").exists():
        raise InterruptedError


def compare(op, u, earlier, r0):
    assert r0 > 0 and torch.isfinite(u).all() and torch.isfinite(earlier).all()
    assert u[~op.free].abs().max() < 1e-6
    residual = op.residual(u)
    assert torch.isfinite(residual).all()
    # Recompute the follower load on the current surface, independent of the previous line search.
    free_error = float(residual[op.free].norm())
    out = dict(
        r_N=free_error,
        r_ratio=free_error / r0,
        delta=float((u - earlier)[op.free].norm() / u[op.free].norm().clamp_min(1e-15)),
        max_mm=float(u.norm(dim=1).max()),
    )
    if op.pressure is not None:
        f = op.load(u)
        z = float(f[:, 2].sum())
        reaction = float(residual[~op.free[:, 2], 2].sum())
        assert z > 0
        out.update(load_z_N=z, reaction_z_N=reaction, balance=abs(z + reaction) / z)
    return out


def passed(r):
    return r["r_ratio"] <= R_TOL and r["delta"] <= U_TOL


def weights(ex, cycle):
    root = OLD / ex
    assert sha(root / "work.csv") == rd(root / "complete.json")["work"]
    file = root / f"refresh-{cycle}.pt"
    assert sha(file) == rows(root / "work.csv")[cycle - 1]["checkpoint"]
    m = VectorTD()
    pack = torch.load(file, weights_only=True, map_location="cpu")
    assert (
        pack["ex"] == ex
        and pack["cycle"] == cycle
        and pack["config"] == sha(OLD / "run.json")
    )
    m.load_state_dict(pack["state"])
    return m


def reference(ex, base, k):
    assert k.startswith(ex + "_train_")
    if ex == "E9":
        root = V / "out/E9_nlgeom_h160" / k
        info = rd(root / "verified.json")
        assert (
            info["split"] == "train"
            and info["case"] == k
            and sha(root / "u.npz") == info["sha"]
        )
        with np.load(root / "u.npz") as data:
            u = torch.tensor(data["u"], dtype=torch.float64)
        return u, info["sha"], info["reaction_z_N"]
    assert ex == "E8"
    g = zarr.open_group(str(base / (k + ".zarr")), mode="r")
    import hashlib

    u = torch.tensor(g["fields/displacement"][0], dtype=torch.float64)
    return u, hashlib.sha256(u.numpy().tobytes()).hexdigest(), None


def run(ex, folder):
    base, params, ids = setup(ex)
    check = rd(CHECK / (ex + ".json"))
    assert sha(CHECK / (ex + ".json")) == rd(CHECK / "complete.json")["checks"][ex]
    assert (
        sha(CHECK / (ex + ".pt")) == check["material"]
        and sha(CHECK / (ex + ".csv")) == check["checks"]
    )
    pack = torch.load(CHECK / (ex + ".pt"), weights_only=True, map_location="cpu")
    assert ids == pack["ids"]
    xi = pack["xi"]
    before, after = [weights(ex, c) for c in (2, 3)]
    evidence = []
    start = time.monotonic()
    for k, row in zip(ids, rows(CHECK / (ex + ".csv")), strict=True):
        stop()
        op, mu, digest = inputs(ex, k, base, params)
        assert digest == row["source"] and k == row["key"]
        with torch.no_grad():
            prev = before(xi, mu, op.free)
            u = after(xi, mu, op.free)
        r0 = float(row["initial_residual_N"])
        result = compare(op, u, prev, r0)
        ref, signature, reaction = reference(ex, base, k)
        assert u.shape == ref.shape
        target = compare(op, ref, ref, r0)
        line = dict(
            key=k,
            initial_N=r0,
            source=digest,
            ref=signature,
            **result,
            ref_r_ratio=target["r_ratio"],
            ref_max_mm=target["max_mm"],
            passed=passed(result),
        )
        if ex == "E9":
            line.update(
                ref_balance=target["balance"],
                ref_load_z=target["load_z_N"],
                ref_reaction_z=target["reaction_z_N"],
                solver_reaction_z=reaction,
                solver_balance=abs(target["load_z_N"] + reaction) / target["load_z_N"],
            )
        evidence.append(line)
        if len(evidence) % 20 == 0:
            table(folder / (ex + ".csv"), evidence)
            print(
                now(),
                ex,
                len(evidence),
                result["r_ratio"],
                target["r_ratio"],
                flush=True,
            )
    assert len(evidence) == 180
    dump(
        folder / (ex + ".json"),
        dict(
            at=now(),
            count=len(evidence),
            seconds=time.monotonic() - start,
            converged=sum(x["passed"] for x in evidence),
            evidence=sha(folder / (ex + ".csv")),
        ),
    )


if __name__ == "__main__":
    assert sys.argv[1:] == ["--train-only"] and __debug__
    torch.set_num_threads(1)
    assert not list(OUT.glob("*/run.json"))
    folder = OUT / commit()[:10]
    record(
        folder,
        dict(
            split="train",
            previous=sha(OLD / "run.json"),
            checks=sha(CHECK / "complete.json"),
            ratios=[R_TOL, U_TOL],
            mechanics=sha(V / "src/td_product9.py"),
            steps=[2, 3],
        ),
    )
    for ex in ("E9", "E8"):
        run(ex, folder)
