"""review15 parity metrics, variable horizons, shells and C3D10. Frozen pre-pilot references."""

import sys
from context import V, sha, commit, now, dump, rd, table

sys.path.insert(0,str(V / "tools/review15"))
from score import metric, topology
from inputs import digest
from dynamic10 import load_case
from solid10 import lift
from shared16 import attach
from local16 import data, design, GROUP, D
import torch
from scipy.spatial import cKDTree
import numpy as np


def read(ex, rid):
    root = data(ex)
    if ex in ("E8", "E9", "09"):
        a = torch.load(
            root / (rid + ".pt"), weights_only=True, mmap=True, map_location="cpu"
        )
        m = a["mesh"]
        mask = torch.ones(len(a["u"]), dtype=torch.bool)
        coords = lift(m["coords"], a["lift"])
        group = m["node_part"][a["lift"][:, 0]]
        key = (digest(m["shells"]), digest(m["part_id"]), digest(a["lift"]))
        return a, a["u"][None], mask, coords, group, key
    a = load_case(root, rid)
    m = a["mesh"]
    mask = torch.zeros(len(m.coords), dtype=torch.bool)
    mask[m.shells[m.material_id != 3].flatten()] = True
    assert torch.equal(mask, a["ar"]["body"])
    assert torch.allclose(
        a["time"], torch.arange(len(a["time"])) * 0.5, atol=0.01, rtol=0
    )
    return (
        a,
        a["targets"]["displacement"][4::4],
        mask,
        m.coords[mask],
        m.node_part[mask],
        topology(a, mask),
    )


def matched_index(source, query):
    # Fallback only when there are no train designs of identical ordered topology.
    # Use rest geometry and part identity only, no registration on observed deformation.
    src, parts = source
    xyz, region = query
    idx = np.zeros(len(xyz), dtype=np.int64)
    fallback = 0
    for part in np.unique(region):
        choices = np.where(parts == part)[0]
        present = np.where(region == part)[0]
        if not len(choices):
            fallback += len(present)
            choices = np.arange(len(src))
        idx[present] = choices[cKDTree(src[choices]).query(xyz[present], k=1)[1]]
    return torch.from_numpy(idx), fallback


def audit(ex):
    p = data(ex)
    ready = rd(p / "ready.json")
    assert ready[ex + ".pt"] == sha(p / (ex + ".pt"))
    meta = torch.load(p / (ex + ".pt"), map_location="cpu", weights_only=True)
    geometry = design(ex)
    ids = meta["train"] + meta["val"]
    assert len(set(ids)) == len(ids)
    record = []
    train = []
    vals = {}
    for rid in ids:
        assert sha(p / (rid + ".pt")) == ready[rid + ".pt"]
        a, u, body, x, part, key = read(ex, rid)
        if "ar" in a:
            b = attach(a, ex, geometry.get(rid))
            v, l = b["params"], b["route"]["shared"]
            assert torch.equal(v[:19], a["params"])
            assert torch.allclose(l[:, 1:5].sum(1), torch.ones(len(l)))
        else:
            v = (a["parameters"].float() - meta["stats"]["params"][0]) / (
                meta["stats"]["params"][1] + 1e-8
            )
            l = a["material"]
            assert torch.allclose(l.sum(1), torch.ones(len(l)))
        assert v.isfinite().all() and l.isfinite().all() and len(u) > 0
        record.append(
            dict(
                id=rid,
                design_sha=digest(v),
                local_sha=digest(l),
                width=len(v),
                channels=l.shape[1],
                mask=digest(body),
                frames=len(u),
                components=3 * len(u) * int(body.sum()),
            )
        )
        if rid in meta["train"]:
            train.append(
                (rid, u[:, body].clone(), x.numpy().copy(), part.numpy().copy(), key)
            )
        else:
            vals[rid] = (u[:, body].clone(), x.numpy().copy(), part.numpy().copy(), key)
    output = []
    for rid, (ref, x, part, key) in vals.items():
        valid = torch.ones(ref.shape[1], dtype=torch.bool)
        template = torch.zeros_like(ref, dtype=torch.float64)
        sums = torch.zeros(len(ref), 3, dtype=torch.float64)
        weights = torch.zeros(len(ref), dtype=torch.float64)
        counts = torch.zeros_like(weights)
        exact = [v for v in train if v[-1] == key]
        fallback = 0
        for candidate in train:
            sid, u, coords, groups, top = candidate
            n = min(len(ref), len(u))
            sums[:n] += u[:n].double().sum(1)
            weights[:n] += u.size(1)
            if exact and top != key:
                continue
            if top == key:
                template[:n] += u[:n].double()
            else:
                index, missing = matched_index((coords, groups), (x, part))
                fallback += missing
                template[:n] += u[:n, index].double()
            counts[:n] += 1
        if torch.any(weights == 0):
            raise ValueError("no training observations at a required physical time")
        vector = (sums / weights[:, None]).float()[:, None].expand_as(ref)
        if torch.any(counts == 0):
            # Ragged E02. Restrict every timestamp to contributors that were still simulated.
            gap = counts == 0
            for sid, u, coords, groups, top in train:
                n = min(len(ref), len(u))
                eligible = torch.where(gap[:n])[0]
                if len(eligible):
                    ind, missing = matched_index((coords, groups), (x, part))
                    fallback += missing
                    template[eligible] += u[eligible][:, ind].double()
                    counts[eligible] += 1
            method = "exact_then_spatial"
        else:
            method = "exact" if exact else "spatial"
        assert counts.min() >= 1
        mapped = template / counts[:, None, None]
        for label, pred in (
            ("zero", torch.zeros_like(ref)),
            ("train_mean", vector),
            ("matched_mean", mapped),
        ):
            result = metric(pred, ref, valid)
            output.append(
                dict(
                    id=rid,
                    ex=ex,
                    model=label,
                    projection=method if label == "matched_mean" else "",
                    missing_part_node_pairs=fallback if label == "matched_mean" else 0,
                    **result,
                )
            )
    result = {}
    for label in ("zero", "train_mean", "matched_mean"):
        group = [r for r in output if r["model"] == label]
        result[label] = sum(r["relative_pct"] for r in group) / len(group)
    if ex in ("E03", "E07", "E10"):
        from context import rows

        previous = rows(V / "out/review15/scored/summary.csv")
        for row in previous:
            if row["ex"] == ex and row["model"] in result:
                assert abs(float(row["case_pct"]) - result[row["model"]]) < 1e-6
    folder = D / "baselines" / ex
    table(folder / "features.csv", record)
    table(folder / "cases.csv", output)
    dump(
        folder / "verified.json",
        dict(
            at=now(),
            commit=commit(),
            code=sha(__file__),
            common=sha(V / "tools/review16/shared16.py"),
            meta=ready[ex + ".pt"],
            data=sha(p / "ready.json"),
            details=sha(folder / "cases.csv"),
            features=sha(folder / "features.csv"),
            train=len(train),
            val=len(vals),
            scores=result,
            exact=sum(r["projection"] == "exact" for r in output),
        ),
    )
    print(now(), ex, len(train), len(vals), result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for example in sys.argv[1:] or GROUP:
        if not (D / "baselines" / example / "verified.json").exists():
            audit(example)
