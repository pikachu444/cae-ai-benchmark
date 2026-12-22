"""Append verified E02 model columns with matching baselines, without opening any other split."""

import hashlib
import math
import sys
from statistics import mean, median
from context import rd, sha, rows, dump, table, record, now, V
from replay35 import OUT, ROOT, BASE, active_jobs, captured, evidence
from dynamic10 import load_case
from independent34 import metric
import torch


def group(xs):
    assert len(xs) > 0

    def total(k):
        return sum(float(a[k]) for a in xs)

    return dict(
        cases=len(xs),
        relative_pct=total("relative_pct") / len(xs),
        median_pct=median(float(a["relative_pct"]) for a in xs),
        pooled_pct=100 * math.sqrt(total("sse_mm2") / total("ref_mm2")),
        rmse_mm=total("rmse_mm") / len(xs),
    )


def cohorts(names, traits):
    sel = {n: traits[n] for n in names}
    return {
        "all": list(sel),
        "below4": [rid for rid in sel if float(sel[rid]["angle"]) < 4],
        "from4": [rid for rid in sel if float(sel[rid]["angle"]) >= 4],
    }


def groups(stats, meta, traits):
    result = []
    for split in ("train", "val"):
        for category, ids in cohorts(meta[split], traits).items():
            for label, by in stats.items():
                if split == "train" and not set(ids) & set(by):
                    continue
                assert set(ids) <= set(by)
                result.append(
                    dict(
                        model=label,
                        split=split,
                        category=category,
                        **group([by[i] for i in ids]),
                    )
                )
    return result


def full(root):
    assert sha(root / "cases.csv") == rd(root / "confirmed.json")["cases"]
    return rows(root / "cases.csv")


def fields(p, meta, result):
    assert sha(p / "fields.pt") == result["fields_sha256"]
    bundle = torch.load(
        p / "fields.pt", weights_only=True, map_location="cpu", mmap=True
    )
    assert list(bundle) == meta["val"]
    return bundle


def inspect_fields(case, v, config):
    mesh = case["mesh"]
    mask = mesh.node_part == 1
    assert torch.equal(mask, case["ar"]["body"])
    top = mask & (mesh.coords[:, 2] == 200)
    assert (
        v["mask"] == hashlib.sha256(mask.numpy().tobytes()).hexdigest()
        and v["config"] == config
    )
    ref = case["targets"]["displacement"][4::4]
    pred = v["u_mm"]
    assert len(ref) >= 3 and v["ticks"] == list(range(2, len(ref) * 2 + 1, 2))
    stats = metric(pred, ref, mask)
    loss = (pred[:, mask].double() - ref[:, mask]).square()
    # The ring at z=120 mm separates distributed bending from local top crushing.
    for height in (0, 40, 80, 120, 160, 184, 200):
        selected = mask & (mesh.coords[:, 2] == height)
        assert selected.any()
        for name, field in (("ref", ref), ("pred", pred)):
            stats[f"{name}_x6_z{height}"] = float(field[2, selected, 0].double().mean())
    fixed = mask & (~case["ar"]["free"]).all(1)
    assert fixed.any() and ref[:, fixed].abs().max() < 1e-6
    stats["fixed_error_sse_pct"] = (
        100 * float(loss[:, fixed[mask]].sum() / loss.sum()) if loss.sum() else 0.0
    )
    for t in (2, 4, 6):
        i = t // 2 - 1
        stats[f"rim_x_{t}"] = float(pred[i, top, 0].double().mean())
        stats[f"ref_rim_x_{t}"] = float(ref[i, top, 0].double().mean())
        stats[f"rim_z_{t}"] = float(pred[i, top, 2].double().mean())
        stats[f"ref_rim_z_{t}"] = float(ref[i, top, 2].double().mean())
        stats[f"err_{t}ms"] = metric(pred[i : i + 1], ref[i : i + 1], mask)[
            "relative_pct"
        ]
    stats.update(
        sse_x_pct=100 * float(loss[:, :, 0].sum() / loss.sum()),
        sse_z_pct=100 * float(loss[:, :, 2].sum() / loss.sum()),
        shared6_pct=metric(pred[:3], ref[:3], mask)["relative_pct"],
        frames=len(ref),
    )
    return stats


def refresh():
    torch.set_num_threads(1)
    app, meta = evidence()
    live = dict(active_jobs())
    source = {k: j["score"]["verified"] for k, j in live.items()}
    key = hashlib.sha256(
        (sha(__file__) + str(sorted(source.items()))).encode()
    ).hexdigest()
    base = OUT / "summary"
    dest = base / key
    if (dest / "verified.json").exists():
        for file, digest in rd(dest / "verified.json")["files"].items():
            assert sha(dest / file) == digest
        return
    assert sha(OUT / "inputs/details.csv") == rd(OUT / "inputs/verified.json")["cases"]
    traits = {a["id"]: a for a in rows(OUT / "inputs/details.csv")}
    scores = {b: {} for b in BASE}
    for a in full(OUT / "baselines"):
        scores[a["model"]][a["id"]] = a
    details = []
    for k, j in live.items():
        label = j["spec"]["model"]
        p, result = captured(k, j)
        assert label not in scores
        bundle = fields(p, meta, result)
        ref = {
            (s["id"], s["model"]): float(s["relative_pct"])
            for s in rows(p / "fields.scored.csv")
        }
        group_row = scores[label] = {}
        for rid in meta["val"]:
            assert bundle[rid]["id"] == rid
            stats = inspect_fields(
                load_case(ROOT, rid), bundle[rid], result["config_sha256"]
            )
            group_row[rid] = stats
            details.append(dict(id=rid, model=label, **stats))
            for name in (*BASE, label):
                assert (
                    abs(ref[rid, name] - float(scores[name][rid]["relative_pct"]))
                    < 1e-7
                )
        assert (
            abs(group(group_row.values())["relative_pct"] - result["relative_pct"])
            < 1e-7
        )
        cpu = OUT / "replay" / k
        if (cpu / "confirmed.json").exists():
            assert rd(cpu / "confirmed.json")["result"] == sha(p / "result.json")
            for row in full(cpu):
                rid = row["id"]
                if row["split"] == "train":
                    assert rid in meta["train"] and rid not in group_row
                    group_row[rid] = row
    feed = groups(scores, meta, traits)
    wide = []
    for rid in meta["val"]:
        wide.append(
            dict(
                **traits[rid],
                **{m: float(data[rid]["relative_pct"]) for m, data in scores.items()},
            )
        )
    record(
        dest,
        dict(
            active=source,
            app=sha(CONT / "application.json"),
            partition="validation and training only",
            cohort="exploratory <4 degrees",
            version=1,
        ),
    )
    table(dest / "validation.csv", wide)
    table(dest / "grouped.csv", feed)
    table(dest / "directions.csv", details)
    md = [
        "### E02 검증 설계별 변형체 변위 상대 L2 (%)",
        "",
        "|설계|각도 (°)|" + "|".join(scores) + "|",
        "|---|---:|" + "---:|" * len(scores),
    ]
    for row in wide:
        md.append(
            f"|{row['id']}|{float(row['angle']):.3f}|"
            + "|".join(f"{row[m]:.3f}" for m in scores)
            + "|"
        )
    md.append(
        "|검증 평균|6건|"
        + "|".join(
            f"{group([by[i] for i in meta['val']])['relative_pct']:.3f}"
            for by in scores.values()
        )
        + "|"
    )
    md += [
        "",
        "검증 6개 설계를 동일 가중했다. zero는 0 예측, train_mean은 학습 평균, matched_mean은 학습 절점 평균이다. 독립 시험은 미채점이다.",
    ]
    (dest / "validation.md").write_text("\n".join(md) + "\n")
    proof = dict(
        at=now(),
        models=len(live),
        key=key,
        files={
            x: sha(dest / x)
            for x in (
                "validation.md",
                "validation.csv",
                "grouped.csv",
                "directions.csv",
            )
        },
    )
    dump(dest / "verified.json", proof)
    dump(base / "current.json", proof)
    print("verified", len(live), key, flush=True)


CONT = V / "out/review34/continuation"
if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--refresh"]
    refresh()
