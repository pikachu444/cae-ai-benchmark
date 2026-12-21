"""Join by immutable ID and physical time. One float64 scorer for all saved mm fields."""

import math
from statistics import mean
import sys
import torch
from replay import EX, MODELS, OUT, DATA, load_case, receipts
from inputs import mask_of, digest
from context import now, rd, dump, rows, table, sha, commit, V


def metric(predicted, truth, mask):
    if predicted.shape != truth.shape or predicted.ndim != 3 or predicted.shape[2] != 3:
        raise ValueError("time x node x xyz required")
    ref = truth[:, mask].to(torch.float64)
    diff = predicted[:, mask].to(torch.float64) - ref
    energy = float(ref.square().sum())
    sse = float(diff.square().sum())
    if not (energy > 0 and math.isfinite(energy + sse)):
        raise FloatingPointError("undefined or nonfinite score")
    return dict(
        relative_pct=100 * math.sqrt(sse / energy),
        rmse_mm=math.sqrt(sse / ref.numel()),
        components=ref.numel(),
        sse_mm2=sse,
        ref_mm2=energy,
    )


def check_original(ex, model, result, cases):
    assert len(result["validation"]) == len(cases)
    assert [r["id"] for r in result["validation"]] == list(cases)
    assert math.isclose(
        mean(x["rel_pct"] for x in result["validation"]), result["relative_pct"]
    )
    assert math.isclose(
        mean(x["rmse_mm"] for x in result["validation"]), result["rmse_mm"]
    )
    stride = 4 if model == "meshgraphnet_ar" else 1
    for r in result["validation"]:
        row = cases[r["id"]]
        assert r["frames"] == row["frames"] // stride
        assert r["components"] == r["frames"] * row["body"] * 3
        assert math.isclose(r["ref_mm2"], row["energy"][stride], rel_tol=1e-10)
        assert math.isclose(100 * math.sqrt(r["sse_mm2"] / r["ref_mm2"]), r["rel_pct"])
        assert math.isclose(math.sqrt(r["sse_mm2"] / r["components"]), r["rmse_mm"])


def topology(a, mask):
    # Compact body-local vertex numbers, ignoring the separate rigid impactor.
    # Preserve part identity and ordering. Do not nearest-neighbour match labels.
    mesh = a["mesh"]
    selected = mesh.material_id != 3
    ids = mesh.shells[selected]
    assert ids.min() >= 0 and mask[ids].all()
    local = (mask.long().cumsum(0) - 1)[ids]
    return digest(local), digest(mesh.part_id[selected])


def same_mesh_means(ex, meta, ready):
    by_mesh = {}
    assert set(meta["train"]).isdisjoint(meta["val"])
    for rid in meta["train"]:
        assert ready[rid + ".pt"] == sha(DATA / (rid + ".pt"))
        a = load_case(DATA, rid)
        mask = mask_of(a["mesh"], ex)
        key = topology(a, mask)
        ticks = torch.round(a["time"] * 2).long()
        assert torch.equal(ticks, torch.arange(meta["horizon"] + 1))
        values = a["targets"]["displacement"][4::4, mask].double()
        assert torch.isfinite(values).all()
        if key not in by_mesh:
            by_mesh[key] = (torch.zeros_like(values), [])
        total, contributors = by_mesh[key]
        total.add_(values)
        contributors.append(rid)
    return {key: (total / len(ids), ids) for key, (total, ids) in by_mesh.items()}


def score(ex, jobs):
    meta = torch.load(DATA / (ex + ".pt"), map_location="cpu", weights_only=True)
    cases = {}
    ready = rd(DATA / "ready.json")
    templates = same_mesh_means(ex, meta, ready)
    entries = []
    provenance = []
    for rid in meta["val"]:
        a = load_case(DATA, rid)
        truth = a["targets"]["displacement"]
        mask = mask_of(a["mesh"], ex)
        assert torch.equal(mask, a["ar"]["body"])
        assert sha(DATA / (rid + ".pt")) == ready[rid + ".pt"]
        time = a["time"]
        ticks = torch.round(time * 2).long()
        assert torch.equal(ticks, torch.arange(meta["horizon"] + 1))
        frame_index = torch.where((ticks > 0) & (ticks % 4 == 0))[0]
        assert torch.allclose(
            time[frame_index],
            torch.arange(1, len(frame_index) + 1) * 2.0,
            atol=0.01,
            rtol=0,
        )
        whole = truth[frame_index]
        cases[rid] = dict(
            frames=len(time) - 1,
            body=int(mask.sum()),
            energy={
                k: float(truth[k::k, mask].double().square().sum()) for k in (1, 4)
            },
        )
        common = dict(
            ex=ex,
            id=rid,
            mask_sha=digest(mask),
            time_sha=digest(time[frame_index]),
            frames=len(whole),
        )
        template, contributors = templates[topology(a, mask)]
        assert template.shape == whole[:, mask].shape and rid not in contributors
        all_body = torch.ones(template.shape[1], dtype=torch.bool)
        entries.append(dict(
            **common, model="matched_mean", training_count=len(contributors),
            training_ids=" ".join(contributors),
            **metric(template, whole[:, mask], all_body),
        ))
        for label, output in [
            ("zero", torch.zeros_like(whole)),
            ("train_mean", meta["norm"]["mu"][frame_index, None, :].expand_as(whole)),
        ]:
            entries.append(dict(**common, model=label, **metric(output, whole, mask)))
        for model in MODELS:
            name, result = jobs[ex, model]
            saved = OUT / "fields" / name.name / (rid + ".pt")
            if not saved.exists():
                continue
            field = torch.load(saved, map_location="cpu", weights_only=True)
            assert field["input"] == ready[rid + ".pt"] and field["rid"] == rid
            assert field["checkpoint"] == result["checkpoint_sha256"]
            index = field["frames"]
            step = 4 if model == "meshgraphnet_ar" else 1
            assert torch.equal(index, torch.arange(step, len(time), step))
            assert torch.equal(field["time_ms"], time[index])
            pred = field["displacement_mm"]
            native = metric(pred, truth[index], mask)
            receipt = next(x for x in result["validation"] if x["id"] == rid)
            common_index = torch.searchsorted(index, frame_index)
            assert torch.equal(index[common_index], frame_index)
            match = metric(pred[common_index], whole, mask)
            entries.append(
                dict(
                    **common,
                    model=model,
                    **match,
                    native_pct=native["relative_pct"],
                    native_mm=native["rmse_mm"],
                    delta_pp=abs(native["relative_pct"] - receipt["rel_pct"]),
                    delta_mm=abs(native["rmse_mm"] - receipt["rmse_mm"]),
                    sha=sha(saved),
                )
            )
    for model in MODELS:
        name, result = jobs[ex, model]
        check_original(ex, model, result, cases)
        f = OUT / "fields" / name.name / "receipt.json"
        if f.exists():
            cert = rd(f)
            assert cert["source"] == sha(name.with_suffix(".json"))
            assert cert["files"] == {
                v["id"]: v["sha"] for v in entries if v["model"] == model
            }
        provenance.append(
            dict(
                ex=ex,
                model=model,
                source=sha(name.with_suffix(".json")),
                certified=f.exists(),
                original_pct=result["relative_pct"],
                original_mm=result["rmse_mm"],
                convergence="미수렴"
                if result["convergence"] == "no_plateau_at_N"
                else "평탄화 관측",
            )
        )
    summary = []
    for label in ["zero", "train_mean", "matched_mean", *MODELS]:
        group = [v for v in entries if v["model"] == label]
        if len(group) != len(cases):
            continue
        assert [v["id"] for v in group] == meta["val"]
        row = dict(
            ex=ex,
            model=label,
            cases=len(group),
            frames=group[0]["frames"],
            case_pct=mean(v["relative_pct"] for v in group),
            case_mm=mean(v["rmse_mm"] for v in group),
            pooled_pct=100
            * math.sqrt(
                sum(v["sse_mm2"] for v in group) / sum(v["ref_mm2"] for v in group)
            ),
            pooled_mm=math.sqrt(
                sum(v["sse_mm2"] for v in group) / sum(v["components"] for v in group)
            ),
        )
        if label in MODELS:
            row.update(next(p for p in provenance if p["model"] == label))
            row.update(
                replay_pct=mean(v["native_pct"] for v in group),
                replay_mm=mean(v["native_mm"] for v in group),
                max_delta_pp=max(v["delta_pp"] for v in group),
                max_delta_mm=max(v["delta_mm"] for v in group),
            )
        summary.append(row)
    return summary, entries, provenance


def main(complete):
    jobs = receipts()
    summary = []
    entries = []
    proof = []
    for ex in EX:
        a, b, c = score(ex, jobs)
        summary.extend(a)
        entries.extend(b)
        proof.extend(c)
    certified = sum(r["certified"] for r in proof)
    print(
        now(), "native receipts", len(proof), "certified replays", certified, flush=True
    )
    for row in summary:
        print(
            row["ex"],
            row["model"],
            *[
                round(row.get(label, 0), 6)
                for label in ("case_pct", "case_mm", "max_delta_pp", "max_delta_mm")
            ],
        )
    if complete:
        assert certified == 21 and len(summary) == 30 and len(entries) == 340
        assert all((OUT / (e + "_inputs.json")).is_file() for e in EX)
        assert sum(x["convergence"] == "미수렴" for x in proof) == 11
    folder = OUT / ("scored" if complete else "partial")
    folder.mkdir(exist_ok=True)
    for name, data in (("cases", entries), ("summary", summary), ("original", proof)):
        table(folder / (name + ".csv"), data)
    dump(
        folder / "receipt.json",
        dict(
            checked=now(),
            commit=commit(),
            code=sha(__file__),
            complete=complete,
            data=sha(DATA / "ready.json"),
            settings=sha(V / "conf/decision_v10.json"),
            certified=certified,
            digests={p.name: sha(p) for p in folder.glob("*.csv")},
            split="val",
            independent=False,
        ),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--partial"], ["--complete"])
    torch.set_num_threads(1)
    main(sys.argv[1] == "--complete")
