"""Exercise the common independent scorer using ONLY the E03 training and validation partitions."""

import sys
from guard34 import D
from prep34 import original
from independent34 import (
    torch,
    V,
    sha,
    rd,
    now,
    check_plan,
    one,
    summarize,
    BASE,
    digest,
    dump,
    table,
)
from context import record, rows
from baselines16 import read, matched_index
from local16 import data
import numpy as np


def means(train, frames, mask, xyz, parts, topology):
    """Project only undeformed coordinates. On ragged series match contributors per physical tick."""
    exact = [r for r in train if r[-1] == topology]
    have = max((len(r[0]) for r in exact), default=0)
    count = torch.zeros(frames, dtype=torch.float64)
    weight = torch.zeros_like(count)
    total = torch.zeros((frames, 3), dtype=torch.float64)
    template = torch.zeros((frames, int(mask.sum()), 3), dtype=torch.float64)
    for u, x, p, k in train:
        n = min(frames, len(u))
        total[:n] += u[:n].double().sum(1)
        weight[:n] += u.size(1)
        if k == topology:
            template[:n] += u[:n].double()
            count[:n] += 1
        elif have < n:
            ix, _ = matched_index((x, p), (xyz, parts))
            template[have:n] += u[have:n, ix].double()
            count[have:n] += 1
    if torch.any(count < 1) or torch.any(weight < 1):
        raise ValueError("uncovered time")
    blank = torch.zeros((frames, len(mask), 3), dtype=torch.float64)
    mapped = blank.clone()
    mapped[:, mask] = template / count[:, None, None]
    blank[:, mask] = (total / weight[:, None]).float().double()[:, None, :]
    return dict(train_mean=blank, matched_mean=mapped)


def run():
    torch.set_num_threads(1)
    ex = "E03"
    tgt = D / "score-validation"
    cfg, ref, src = original("geotransolver", ex, 41)
    meta = cfg["examples"][ex]
    train_ids = meta["train"]
    ids = meta["val"]
    assert not set(ids).intersection(train_ids)
    model = ref["model"]
    plan = dict(
        track="p1_dynamic",
        example=ex,
        unit="mm",
        time_unit="ms",
        mode="history",
        split="validation",
        stratum="validation",
        ids=ids,
        train_ids=train_ids,
        validation_ids=ids,
        training_digest=meta["files"][ex + ".pt"],
        models={model: dict(config=ref["config"], flag="")},
    )
    check_plan(plan)
    assert sha(src / "fields.pt") == rd(src / "result.json")["fields_sha256"]
    fields = torch.load(
        src / "fields.pt", map_location="cpu", weights_only=True, mmap=True
    )
    assert list(fields) == ids

    def get(k):
        assert k in train_ids or k in ids
        assert sha(data(ex) / (k + ".pt")) == meta["files"][k + ".pt"]
        return read(ex, k)

    train = []
    for k in train_ids:
        _, u, mask, x, part, top = get(k)
        train.append((u[:, mask].clone(), x.numpy(), part.numpy(), top))
    values = []
    for k in ids:
        _, y, mask, x, p, top = get(k)
        item = fields[k]
        assert item["mask"] == digest(mask) and item["config"] == ref["config"]
        guide = dict(
            id=k,
            example=ex,
            mask=mask,
            unit="mm",
            time_unit="ms",
            ticks=list(range(2, len(y) * 2 + 1, 2)),
            mesh=top,
            u_mm=y,
            baseline_train=plan["training_digest"],
            baselines=means(train, len(y), mask, x.numpy(), p.numpy(), top),
        )
        values.extend(
            one(
                plan,
                k,
                guide,
                {
                    model: dict(
                        item, mode="history", unit="mm", time_unit="ms", mesh=top
                    )
                },
            )
        )
    report = summarize(values, plan)
    for m in [model, *BASE]:
        np.testing.assert_allclose(
            report["scores"][m]["relative_pct"]["v"],
            ref["case_pct" if m == model else m],
            rtol=1.0e-10,
        )
    old = {(r["id"], r["model"]): r for r in rows(src / "fields.scored.csv")}
    assert len(old) == len(values)
    for r in values:
        row = old[r["id"], r["model"]]
        for which in ["relative_pct", "rmse_mm", "ref_mm2", "sse_mm2"]:
            np.testing.assert_allclose(float(row[which]), r[which], rtol=1e-10)
    if not (tgt / "verified.json").exists():
        record(
            tgt,
            dict(
                split="validation",
                ids=ids,
                proof=ref["proof"],
                scorer=sha(V / "tools/review34/independent34.py"),
                training=plan["training_digest"],
            ),
        )
        table(tgt / "cases.csv", values)
        dump(tgt / "aggregate.json", report)
        dump(
            tgt / "verified.json",
            dict(
                at=now(),
                aggregate=sha(tgt / "aggregate.json"),
                cases=sha(tgt / "cases.csv"),
                observations=len(values),
            ),
        )
    assert report == rd(tgt / "aggregate.json")
    print(
        len(ids),
        len(values),
        [report["scores"][m]["relative_pct"]["v"] for m in [model, *BASE]],
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--validation-only"]
    run()
