"""Common deformable history checks; leave the selected training design out of both means."""

import sys
import numpy as np
from context import sha, record, rows, table, dump, rd, now
from impact32 import D, BASE, dynamic, INPUT
from applicability30 import topology

OUT = D.parent / "body"


def identity(a):
    rigid = [p["id"] for p in a["parts"] if p["rigid"]]
    mask = ~np.isin(a["node_part"], rigid)
    keep = ~np.isin(a["part"], rigid)
    active = a["quad"][keep]
    assert mask[active].all()
    return mask, topology((mask.cumsum() - 1)[active], a["part"][keep])


def field(row):
    assert row["split"] == "train"
    k = row["key"]
    loc = BASE / "out/field10" / (k + ".npz")
    ref = rd(loc.with_suffix(".json"))
    assert ref["sha"] == sha(loc) and row["artifact_sha"] == ref["deck"]
    a, _ = dynamic(row)
    mask, key = identity(a)
    with np.load(loc) as z:
        assert str(z["h3d"]) == ref["checksum"] and np.array_equal(
            z["ts"], np.arange(121) * 0.5
        )
        return mask, key, z["displacement"][1:, mask]


def measure(y, u):
    e = y - u
    return dict(
        rel_pct=100 * float(np.linalg.norm(e) / np.linalg.norm(y)),
        rmse_mm=float(np.sqrt((e * e).mean())),
    )


def prepare(ex):
    source = [
        r
        for r in rows(BASE / "out/verified.csv")
        if r["split"] == "train" and r["case"] == ex
    ]
    chosen = [
        r["key"]
        for r in rows(INPUT / "check.csv")
        if r["ex"] == ex and r["check"] == "failed"
    ]
    assert len(source) == 32 and len(chosen) == 2
    folder = OUT / ex
    record(
        folder,
        dict(
            cases=chosen,
            train=[a["key"] for a in source],
            method="per-time component mean, node count weighted; matched connectivity; leave one out",
        ),
    )
    sums = np.zeros((120, 1, 3))
    count = 0
    selected = {}
    source.sort(key=lambda a: a["key"] not in chosen)
    for r in source:
        k = r["key"]
        mask, digest, u = field(r)
        sums += u.sum(1, keepdims=True)
        count += u.shape[1]
        if k in chosen:
            selected[k] = [mask, digest, u, np.zeros_like(u), []]
        for query, (m, h, ref, total, contributors) in selected.items():
            if k != query and digest == h:
                assert u.shape == ref.shape
                total += u
                contributors.append(k)
    assert set(selected) == set(chosen)
    for q, (mask, h, ref, total, ids) in selected.items():
        if ids:
            total /= len(ids)
        avg = (sums - ref.sum(1, keepdims=True)) / (count - ref.shape[1])
        assert q not in ids
        path = folder / (q + ".npz")
        with path.open("xb") as f:
            np.savez_compressed(
                f, matched=total if ids else np.array([]), mean=avg, mask=mask
            )
        dump(
            path.with_suffix(".json"), dict(sha=sha(path), contributors=ids, topology=h)
        )
    dump(folder / "finished.json", dict(at=now(), count=len(source)))


def score(ex):
    folder = OUT / ex
    root = D / "contact" / ex
    records = rows(root / "results.csv")
    src = {
        r["key"]: r
        for r in rows(BASE / "out/verified.csv")
        if r["split"] == "train" and r["case"] == ex
    }
    answer = []
    for info in records:
        k = info["key"]
        mask, digest, y = field(src[k])
        ref = rd(folder / (k + ".json"))
        assert digest == ref["topology"]
        path = root / (k + ".npz")
        assert sha(path) == info["result"] and sha(folder / (k + ".npz")) == ref["sha"]
        with np.load(path) as z, np.load(folder / (k + ".npz")) as b:
            assert np.array_equal(b["mask"], mask)
            n = min(len(z["times"]) - 1, 120)
            if not n:
                continue
            np.testing.assert_array_equal(
                z["times"][1 : n + 1], np.arange(1, n + 1) * 0.5
            )
            full = info["state"] == "complete"
            if full:
                assert n == 120 and z["times"][-1] == 60.05
            pred = z["u"][1 : n + 1, mask]
            base = dict(model=pred, zero=0, train=b["mean"][:n])
            if ref["contributors"]:
                base["matched"] = b["matched"][:n]
            row = dict(key=k, whole=full, frames=n, same=len(ref["contributors"]))
            for name, values in base.items():
                row.update(
                    {name + "_" + k2: v for k2, v in measure(y[:n], values).items()}
                )
            assert (
                abs(
                    row["model_rel_pct"]
                    - float(info[("history_" if full else "prefix_") + "l2_pct"])
                )
                < 1e-8
            )
            answer.append(row)
    table(folder / "scores.csv", answer)


if __name__ == "__main__":
    assert __debug__
    for ex in ["01", "02"]:
        if sys.argv[1] == "--prepare":
            prepare(ex)
        elif sys.argv[1] == "--score" and (D / "contact" / ex / "results.csv").exists():
            score(ex)
