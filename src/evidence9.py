"""Independent read-only audit of the two LR receipts. No API, device, or test-set access."""

import math
import statistics
import sys
import subprocess
import hashlib
from context import V, rd, rows, sha
from protocol7 import json_sha

ROOT = V / "out/review9"
OLD = ROOT / "cae-p1-search-shared-v9"
LATE = ROOT / "cae-p1-search-rest-v9"
CFG = V / "conf/decision_v9.json"
NAMES = {
    "lite-5M": "Crashtral-lite 5M",
    "lite-29M": "Crashtral-lite 29M",
    "meshgraphnet": "MGN 직접형",
    "meshgraphnet_ar": "MGN-AR",
    "figconvunet": "FIGConvUNet",
    "transolver": "Transolver",
    "geotransolver": "GeoTransolver",
}
EX = ("E03", "E07", "E10")


def read_one(folder, spec, slot):
    launch = rd(folder / "run.json")
    plan = launch["config"]["plan"]
    assert plan["policy_sha"] == sha(CFG)
    received = folder / "received"
    path = received / (spec["id"] + ".json")
    gpu = received / f"gpu{slot}"
    if not path.exists():
        assert folder == OLD and spec["id"] == "meshgraphnet_ar-E10-2"
        path = ROOT / "carry" / path.name
        recovered = rd(path)
        source = rd(path.parent / "by_case/run.json")
        assert (
            recovered["validation_checkpoint_sha"]
            == source["config"]["source"]
            == sha(gpu / "last.pt")
        )
        assert recovered["validation_updates"] == 0
        # The recovery receipt recorded HEAD on entry and the result captured
        # HEAD on exit. Require identical evaluation sources at both revisions.
        start, finish = source["code"], recovered["validation_commit"]
        for revision in (start, finish):
            content = subprocess.check_output(
                ["git", "-C", str(V), "show", revision + ":src/recover9.py"]
            )
            assert hashlib.sha256(content).hexdigest() == source["source"]
        changed = subprocess.check_output(
            ["git", "-C", str(V), "diff", "--name-only", start, finish], text=True
        )
        assert set(changed.splitlines()) <= {
            "src/test_grid9.py",
            "src/evidence9.py",
            "docs/FIDELITY_AUDIT.md",
        }
        assert recovered["validation_device"] == "oracle_cpu"
        for item in recovered["validation"]:
            assert item == rd(path.parent / "by_case" / (item["id"] + ".json"))
        assert recovered["peak_mib"] is None and recovered["seconds"] is None
    row = rd(path)
    assert row["session"] == rd(received / "identity.json")["session"]
    assert row["worker"] == rd(gpu / "identity.json")["session"]
    assert row["commit"] == launch["code"] and row["run_id"] == plan["run_id"]
    assert row["spec"] == spec and row["config_sha256"] == json_sha([plan, spec])
    assert row["slot"] == slot and spec["batch"] == 1 and spec["seed"] == 41
    assert row["samples"] == row["updates"] == spec["updates"] == 800
    if row["seconds"] is not None:
        assert row["seconds"] > 0 and row["peak_mib"] > 0
        assert len(row["history"]) == 8 and all(map(math.isfinite, row["history"]))
    meta = rd(ROOT / "prepared" / (spec["ex"] + ".json"))
    full = spec["model"] in ("meshgraphnet", "transolver", "figconvunet")
    assert row["supervised_times"] == (meta["horizon"] if full else 1) * 800
    frames = meta["horizon"] // (4 if spec["model"] == "meshgraphnet_ar" else 1)
    val = row["validation"]
    assert [r["id"] for r in val] == meta["val"] and all(
        r["frames"] == frames for r in val
    )
    for metric, key in (("relative_pct", "rel_pct"), ("rmse_mm", "rmse_mm")):
        values = [r[key] for r in val]
        assert all(0 < v < math.inf for v in values)
        assert math.isclose(row[metric], math.fsum(values) / len(val), rel_tol=1e-12)
    return row


def prior():
    orig = rd(OLD / "run.json")["config"]["plan"]
    rest = rd(LATE / "run.json")["config"]["plan"]
    assert orig["slots"] == rest["slots"] and rest["offset"] == 3
    assert orig["data"] == rest["data"] and orig["policy_sha"] == rest["policy_sha"]
    assert rd(OLD / "closed.json")["restored"] and rd(OLD / "remote.json")["is_private"]
    result = {}
    for i, q in enumerate(orig["slots"]):
        for spec in q[:3]:
            result[spec["id"]] = read_one(OLD, spec, i)
    assert len(result) == 6
    assert result == {x["spec"]["id"]: x for x in rd(ROOT / "carry/verified.json")}
    return list(result.values())


def check():
    settings = rd(CFG)
    entries = prior()
    cert = rd(LATE / "verified.json")
    assert not cert["main_released"] and not settings["approval"]["main_runs"]
    for i, q in enumerate(rd(LATE / "run.json")["config"]["plan"]["slots"]):
        entries.extend(read_one(LATE, spec, i) for spec in q[3:])
    assert len(entries) == len(set(r["spec"]["id"] for r in entries)) == 63
    assert sum(r["updates"] for r in entries) == 50400
    assert sum(len(r["validation"]) for r in entries) == 714
    print("|모델|낮음·기준·높음의 상대 점수|선정 LR|E03|E07|E10|")
    print("|---|---|---:|---:|---:|---:|")
    chosen = {}
    for model, label in NAMES.items():
        base = settings["lr"]["anchors"][model]
        candidates = (base / 2, base, base * 2)
        indexed = {
            (e["spec"]["ex"], e["spec"]["rate"]): e
            for e in entries
            if e["spec"]["model"] == model
        }
        assert len(indexed) == 9
        # Normalization constants do not change the minimizer. Use independent products.
        product = {
            lr: math.prod(indexed[ex, lr]["relative_pct"] for ex in EX)
            for lr in candidates
        }
        best = min(product, key=lambda lr: (product[lr], lr))
        denom = math.prod(
            min(indexed[ex, lr]["relative_pct"] for lr in candidates) for ex in EX
        )
        score = [(product[lr] / denom) ** (1 / 3) for lr in candidates]
        selected = cert["selected"][model]
        assert best == selected["rate"]
        assert all(
            math.isclose(a, b, rel_tol=1e-12)
            for a, b in zip(score, selected["ratios"], strict=True)
        )
        chosen[model] = [indexed[ex, best] for ex in EX]
        rates = " / ".join(f"{s:.5f}" for s in score)
        metrics = "|".join(
            f"{r['relative_pct']:.3f} / {r['rmse_mm']:.4f}" for r in chosen[model]
        )
        print(f"|{label}|{rates}|{best:.3g}|{metrics}|")
    ref = read_one(LATE, cert["control"]["spec"], 0)
    better = chosen["figconvunet"][0]
    assert (
        ref == cert["control"]
        and ref["spec"]["ex"] == "E03"
        and ref["spec"]["role"] == "control"
    )
    assert ref["spec"]["rate"] == better["spec"]["rate"]
    assert ref["started"] >= max(row["ended"] for row in entries)
    print(
        "E03 원 범위",
        ref["relative_pct"],
        ref["rmse_mm"],
        "새 범위",
        better["relative_pct"],
        better["rmse_mm"],
    )
    # Paired design-level resampling. This conditional comparison after selecting
    # the rate does not estimate random initialization or selection uncertainty.
    import numpy as np

    assert [r["id"] for r in better["validation"]] == [
        r["id"] for r in ref["validation"]
    ]
    ix = np.random.default_rng(7842).integers(15, size=(5000, 15))
    for metric in ("rel_pct", "rmse_mm"):
        delta = np.array(
            [
                new[metric] - old[metric]
                for new, old in zip(
                    better["validation"], ref["validation"], strict=True
                )
            ]
        )
        assert len(delta) == 15
        print(
            "new minus original",
            metric,
            delta.mean(),
            np.quantile(delta[ix].mean(1), [0.025, 0.975]),
            "lower",
            int((delta < 0).sum()),
        )
    # CSV uses receipt order (CPU recovery last within the first six).
    csv_rows = rows(LATE / "validation.csv")
    by_id = {row["id"]: row for row in csv_rows}
    assert len(csv_rows) == len(by_id) == 64
    assert set(by_id) == {trial["spec"]["id"] for trial in entries + [ref]}
    for trial in entries + [ref]:
        row = by_id[trial["spec"]["id"]]
        assert row["session"] == trial["session"]
        assert all(row[k] == str(v) for k, v in trial["spec"].items())
        assert (
            row["id"] == trial["spec"]["id"]
            and row["config_sha256"] == trial["config_sha256"]
        )
        for key in ("relative_pct", "rmse_mm", "samples", "supervised_times"):
            assert float(row[key]) == trial[key]
    print("감독 시점 수", sum(r["supervised_times"] for r in entries))
    for m in NAMES:
        group = [
            r for r in entries if r["spec"]["model"] == m and r["seconds"] is not None
        ]
        by_ex = [
            statistics.mean(r["seconds"] / 800 for r in group if r["spec"]["ex"] == ex)
            for ex in EX
        ]
        print(
            m,
            len(group),
            "s/step",
            *(round(x, 5) for x in by_ex),
            "peak MiB",
            round(max(r["peak_mib"] for r in group), 1),
        )
    for folder in sorted(ROOT.glob("cae-p1-*")):
        cost = (
            rd(folder / "after.json")["used_s"] - rd(folder / "before.json")["used_s"]
        )
        print(folder.name, "quota s", round(cost, 3))


if __name__ == "__main__":
    if sys.argv[1:] == ["--prior"]:
        for r in prior():
            print(r["spec"]["id"], r["relative_pct"], r["rmse_mm"])
    elif not sys.argv[1:]:
        check()
    else:
        raise SystemExit("use --prior or no arguments")
