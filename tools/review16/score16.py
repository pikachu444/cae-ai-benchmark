"""Reopen saved fields and score with review15.metric. No direct use of trainer scores for gate decisions."""

import sys
import math
import statistics
import torch
from context import V, rd, rows, table, sha, now, commit, dump
from local16 import D, R, data
from baselines16 import metric, read, digest
from dynamic10 import Dynamic, load_case


def check(ex):
    path = D / "baselines" / ex
    proof = rd(path / "verified.json")
    assert sha(data(ex) / "ready.json") == proof["data"]
    assert sha(path / "features.csv") == proof["features"]
    assert sha(path / "cases.csv") == proof["details"]
    return (
        proof,
        rows(path / "cases.csv"),
        {r["id"]: r for r in rows(path / "features.csv")},
    )


def rescore(ex, receipt, path, legacy):
    spec = receipt["spec"]
    raw = [v["id"] for v in receipt["validation"]]
    refs, baselines, identities = check(ex)
    batch = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    ids = rd(data(ex) / (ex + ".json"))["val"]
    assert raw == ids == list(batch)
    model = spec["model"]
    entries = []
    for rid, logged in zip(ids, receipt["validation"], strict=True):
        item = batch[rid]
        _, truth, body, *_ = read(ex, rid)
        assert item["mask"] == identities[rid]["mask"] == digest(body)
        assert item["id"] == rid and item["config"] == receipt["config_sha256"]
        assert item["ticks"] == (
            [0] if ex in ("09", "E8", "E9") else list(range(2, 2 * len(truth) + 1, 2))
        )
        score = metric(item["u_mm"], truth, body)
        if not legacy:
            for a, b in [
                ("relative_pct", "rel_pct"),
                ("rmse_mm", "rmse_mm"),
                ("ref_mm2", "ref_mm2"),
                ("sse_mm2", "sse_mm2"),
            ]:
                assert math.isclose(score[a], logged[b], rel_tol=1e-8, abs_tol=1e-12)
        for base in baselines:
            if base["id"] == rid:
                assert score["components"] == int(base["components"])
                assert math.isclose(
                    score["ref_mm2"], float(base["ref_mm2"]), rel_tol=1e-10
                )
        entries.append(dict(id=rid, model=model, ex=ex, **score))
    detail = path.with_suffix(".scored.csv")
    table(detail, entries + baselines)
    return dict(
        id=spec["id"],
        model=model,
        ex=ex,
        rate=spec["rate"],
        updates=receipt["updates"],
        case_pct=statistics.mean(r["relative_pct"] for r in entries),
        case_mm=statistics.mean(r["rmse_mm"] for r in entries),
        pooled_pct=100
        * math.sqrt(
            sum(r["sse_mm2"] for r in entries) / sum(r["ref_mm2"] for r in entries)
        ),
        pooled_mm=math.sqrt(
            sum(r["sse_mm2"] for r in entries) / sum(r["components"] for r in entries)
        ),
        **refs["scores"],
        convergence=receipt["convergence"],
        config=receipt["config_sha256"],
        fields=sha(path),
        detail=sha(detail),
        baseline=sha(D / "baselines" / ex / "verified.json"),
        legacy=legacy,
        citation=False,
        split="validation",
    )


@torch.inference_mode()
def recover(directory, row):
    ex = row["ex"]
    src = directory / "received"
    receipt = rd(src / (row["id"] + ".json"))
    path = src / (row["id"] + ".pt")
    assert sha(path) == row["checkpoint_sha256"] == receipt["checkpoint_sha256"]
    dest = D / "legacy" / directory.name
    dest.mkdir(exist_ok=True, parents=True)
    saved = dest / (row["id"] + ".fields.pt")
    if not saved.exists():
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        assert (
            state["spec"] == receipt["spec"]
            and state["config_sha256"] == row["config_sha256"]
        )
        assert state["updates"] == 8000
        root = data(ex)
        run = Dynamic(root, state["spec"], "cpu")
        run.model.load_state_dict(state["state"], strict=True)
        run.model.eval()
        fields = {}
        for rid in run.meta["val"]:
            a = load_case(root, rid)
            assert sha(root / (rid + ".pt")) == rd(root / "ready.json")[rid + ".pt"]
            a["targets"] = {}
            if run.tc:
                from nemo8.reference import physical

                inputs = run.inputs(a)
                y = torch.stack(
                    [
                        physical(run.model(**inputs, frame=j), run.stats["position"])
                        - a["mesh"].coords
                        for j in range(4, len(a["time"]), 4)
                    ]
                )
            else:
                y = run.prediction(a, lambda: None)
                if not run.ar:
                    y = y[3::4]
            fields[rid] = dict(
                id=rid,
                mask=digest(a["ar"]["body"]),
                config=row["config_sha256"],
                ticks=list(range(2, len(y) * 2 + 1, 2)),
                u_mm=y.clone(),
            )
        torch.save(fields, saved.with_suffix(".tmp"))
        saved.with_suffix(".tmp").replace(saved)
    return rescore(ex, receipt, saved, True)


def old(wave):
    assert wave in ("plate", "rail")
    folder = R / ("cae-main-" + wave + "-v10")
    assert rd(folder / "verified.json")["sha"] == sha(folder / "validation.csv")
    result = []
    for row in sorted(
        rows(folder / "validation.csv"),
        key=lambda x: x["model"] in ("geotransolver", "meshgraphnet_ar"),
    ):
        entry = recover(folder, row)
        print(now(), entry["id"], entry["case_pct"], flush=True)
        result.append(entry)
        table(D / "legacy" / folder.name / "summary.csv", result)
    assert len(result) == 14
    dump(
        D / "legacy" / folder.name / "verified.json",
        dict(
            count=len(result),
            at=now(),
            source=sha(folder / "validation.csv"),
            commit=commit(),
            scorer=sha(V / "tools/review15/score.py"),
            code=sha(__file__),
            citation=False,
        ),
    )


def current(folder):
    results = []
    plan = rd(folder / "run.json")["config"]["plan"]
    for spec in sum(plan["slots"], []):
        prefix = folder / "received" / spec["id"]
        receipt = rd(str(prefix) + ".json")
        path = prefix.parent / (spec["id"] + ".fields.pt")
        assert sha(path) == receipt["fields_sha256"] and receipt["spec"] == spec
        results.append(rescore(spec["ex"], receipt, path, False))
    table(folder / "scored.csv", results)
    dump(
        folder / "rescore.json",
        dict(
            at=now(),
            count=len(results),
            commit=commit(),
            code=sha(__file__),
            metric=sha(V / "tools/review15/score.py"),
            scores=sha(folder / "scored.csv"),
            validation=True,
        ),
    )


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    if sys.argv[1] == "legacy":
        old(sys.argv[2])
    else:
        assert sys.argv[1].startswith("cae-v16-") and "/" not in sys.argv[1]
        current(R / sys.argv[1])
