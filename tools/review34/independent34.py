"""One-pass common field scorer. No repository data discovery and no training.

The final release passes a frozen roster and explicit, hash-bound tensor bundles.
Each call covers one example, stratum and prediction mode for all eligible models.
Kept separate from template rendering, which consumes only aggregate JSON.
"""

import hashlib
import io
import math
from pathlib import Path
import json
import sys
from statistics import mean
from itertools import combinations

import numpy as np
import torch
from context import V, sha, rd, now, dump, table, commit

sys.path.insert(0, str(V / "tools/review15"))
from score import metric
from inputs import digest

BASE = ("zero", "train_mean", "matched_mean")
STATIC = {"E8", "E9", "09"}
KINDS = {
    "p1_dynamic": {f"E{i:02d}" for i in range(1, 11)},
    "p2_collision": {"01", "02"},
    "p1_static": {"E8", "E9"},
    "p2_phone": {"09"},
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_plan(plan):
    ex = plan["example"]
    require(ex in KINDS[plan["track"]], "track/example mismatch")
    require(plan["unit"] == "mm" and plan["time_unit"] == "ms", "physical units")
    require(
        plan["mode"] in (("static",) if ex in STATIC else ("history", "one_step")),
        "do not pool one step and history",
    )
    split = plan["split"]
    require(split in ("synthetic", "validation", "independent"), "split")
    if split == "independent":
        require(plan["frozen"] is True, "frozen protocol required")
        strata = (
            ("interp", "extra", "structure")
            if plan["track"].startswith("p2")
            else ("test",)
        )
        require(plan["stratum"] in strata, "separate holdouts")
    ids = plan["ids"]
    require(ids and len(set(ids)) == len(ids), "duplicate or empty case list")
    require(not set(ids).intersection(plan["train_ids"]), "training leakage")
    require(
        not set(plan["train_ids"]).intersection(plan["validation_ids"]),
        "validation leakage",
    )
    if split == "independent":
        require(not set(ids).intersection(plan["validation_ids"]), "validation leakage")
    if split == "validation":
        require(ids == plan["validation_ids"], "incomplete validation list")
    require(
        plan["models"] and not set(BASE).intersection(plan["models"]), "invalid roster"
    )
    for name, spec in plan["models"].items():
        require(
            len(spec["config"]) == 64 and spec["flag"] in ("", "†"), "model identity"
        )
        if split == "independent":
            require(
                spec["status"] == "frozen" and not spec.get("withdrawn"),
                "ineligible run",
            )
    return ex


def ci(x, idx):
    vals = np.asarray(x, float)
    require(np.isfinite(vals).all(), "invalid observations")
    low, high = np.percentile(vals[idx].mean(1), [2.5, 97.5])
    return {"v": float(vals.mean()), "lo": float(low), "hi": float(high)}


def summarize(lines, plan):
    check_plan(plan)
    ids = plan["ids"]
    labels = [*plan["models"], *BASE]
    by = {(r["id"], r["model"]): r for r in lines}
    require(
        len(by) == len(lines) and set(by) == {(rid, m) for rid in ids for m in labels},
        "incomplete score matrix",
    )
    idx = np.random.default_rng(41).integers(len(ids), size=(10000, len(ids)))
    vectors = {}
    entries = {}
    for label in labels:
        v = [by[rid, label] for rid in ids]
        vectors[label] = np.array([r["relative_pct"] for r in v])
        sse = sum(r["sse_mm2"] for r in v)
        info = ci(vectors[label], idx)
        info.update(flag=plan["models"].get(label, {}).get("flag", ""), sig=True)
        entries[label] = dict(
            relative_pct=info,
            rmse_mm=ci([r["rmse_mm"] for r in v], idx),
            pooled_pct=100 * math.sqrt(sse / sum(r["ref_mm2"] for r in v)),
            pooled_mm=math.sqrt(sse / sum(r["components"] for r in v)),
        )
        for name in ("abs_probe_mm", "abs_peak_mm", "abs_peak_time_ms"):
            if all(r.get(name) is not None for r in v):
                entries[label][name] = ci([r[name] for r in v], idx)
    best = min(plan["models"], key=lambda m: entries[m]["relative_pct"]["v"])
    top = entries[best]["relative_pct"]
    paired = []
    for m in plan["models"]:
        item = entries[m]["relative_pct"]
        item["sig"] = m == best or item["lo"] > top["hi"]
    for a, b in combinations(labels, 2):
        if a not in BASE:
            paired.append(
                dict(first=a, second=b, delta_pp=ci(vectors[a] - vectors[b], idx))
            )
    return dict(
        **{k: plan[k] for k in ("track", "example", "mode", "split", "stratum")},
        cases=len(ids),
        bootstrap=10000,
        seed=41,
        scores=entries,
        paired=paired,
    )


def response(u, ticks, probe):
    if not probe:
        return {}
    axis = probe["axis"]
    require(axis in (0, 1, 2), "axis")
    ids = probe["nodes"]
    require(
        ids and min(ids) >= 0 and max(ids) < u.shape[1] and len(set(ids)) == len(ids),
        "probe nodes",
    )
    v = u[:, ids, axis].double()
    if probe["type"] == "signed":
        require(len(ids) == 1, "one specified node")
        trace = v[:, 0]
        position = int(torch.argmax(trace.abs()))
    elif probe["type"] == "maximum_abs":
        trace = v.abs().amax(1)
        position = int(torch.argmax(trace))
    else:
        require(
            probe["type"] == "mean_direction" and probe["sign"] in (-1, 1),
            "unsupported physical definition",
        )
        trace = v.mean(1) * probe["sign"]
        position = int(torch.argmax(trace))
    return dict(value=float(trace[position]), time=ticks[position])


def one(plan, rid, ref, forecasts):
    """Common reference defines coordinates, mask and physical samples, never the submitted predictor."""
    truth, mask, ticks = ref["u_mm"], ref["mask"], ref["ticks"]
    require(ref["id"] == rid and ref["example"] == plan["example"], "example or id")
    require(ref["unit"] == "mm" and ref["time_unit"] == "ms", "reference units")
    require(
        mask.dtype == torch.bool
        and mask.ndim == 1
        and mask.any()
        and mask.numel() == truth.shape[1],
        "mask",
    )
    require(
        len(truth) == len(ticks) > 0 and torch.isfinite(truth).all(), "invalid truth"
    )
    static = plan["mode"] == "static"
    require(
        ticks == ([0] if static else list(range(2, 2 * len(ticks) + 1, 2))), "clock"
    )
    if static:
        require(bool(mask.all()), "C3D10 physical nodes")
    require(set(forecasts) == set(plan["models"]), "missing predictions")
    require(
        ref["baseline_train"] == plan["training_digest"], "baseline training source"
    )
    require(set(ref["baselines"]) == set(BASE[1:]), "need both trained baselines")
    probe = ref.get("probe")
    if probe:
        require(
            all(0 <= i < len(mask) and bool(mask[i]) for i in probe["nodes"]),
            "non-body probe",
        )
    y = response(truth, ticks, probe)
    fields = {"zero": torch.zeros_like(truth), **ref["baselines"]}
    for m, x in forecasts.items():
        require(
            x["id"] == rid and x["ticks"] == ticks and x["mask"] == digest(mask),
            "id/frames/mask mismatch",
        )
        require(
            x["config"] == plan["models"][m]["config"] and x["mode"] == plan["mode"],
            "config/mode",
        )
        require(
            x["unit"] == "mm" and x["time_unit"] == "ms" and x["mesh"] == ref["mesh"],
            "units/topology",
        )
        fields[m] = x["u_mm"]
    result = []
    for m, u in fields.items():
        require(torch.isfinite(u).all(), "nonfinite prediction")
        row = dict(id=rid, model=m, **metric(u, truth, mask))
        if probe:
            est = response(u, ticks, probe)
            row.update(reference_mm=y["value"], predicted_mm=est["value"])
            if static:
                row.update(abs_probe_mm=abs(est["value"] - y["value"]))
            else:
                row.update(
                    abs_peak_mm=abs(est["value"] - y["value"]),
                    ref_ms=y["time"],
                    pred_ms=est["time"],
                    abs_peak_time_ms=abs(est["time"] - y["time"]),
                )
        result.append(row)
    return result


def score_release(manifest, expected, output_root):
    """Release hash is supplied independently. An exclusive run directory prevents accidental re-scoring."""
    payload = manifest.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected, "unapproved manifest")
    plan = json.loads(payload)
    ex = check_plan(plan)
    require(set(plan["bundles"]) == set(plan["ids"]), "coverage")
    require(
        plan["metric"] == sha(V / "tools/review15/score.py"), "common metric changed"
    )
    dest = (
        output_root
        / plan["split"]
        / plan["track"]
        / ex
        / plan["stratum"]
        / plan["mode"]
    )
    require(plan["stratum"].isalnum(), "invalid stratum")
    dest.mkdir(parents=True, exist_ok=False)
    dump(
        dest / "run.json",
        dict(
            at=now(),
            manifest=expected,
            script=sha(__file__),
            code=commit(),
            metric=plan["metric"],
        ),
    )
    lines = []
    for rid in plan["ids"]:
        item = plan["bundles"][rid]
        path = (manifest.parent / item["file"]).resolve()
        require(path.is_relative_to(manifest.parent.resolve()), "outside bundle root")
        blob = path.read_bytes()
        require(hashlib.sha256(blob).hexdigest() == item["sha"], "corrupt bundle")
        obj = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
        lines.extend(one(plan, rid, obj["reference"], obj["forecasts"]))
        del obj, blob
    report = summarize(lines, plan)
    table(dest / "cases.csv", lines)
    dump(dest / "aggregate.json", report)
    dump(
        dest / "verified.json",
        dict(
            at=now(),
            manifest=expected,
            run=sha(dest / "run.json"),
            cases=sha(dest / "cases.csv"),
            aggregate=sha(dest / "aggregate.json"),
        ),
    )
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("approved_sha256")
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    score_release(args.manifest, args.approved_sha256, args.output_root)
