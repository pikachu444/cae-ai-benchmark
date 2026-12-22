"""Offline review of existing validation tables. No model, dataset, remote or scheduler access."""

from pathlib import Path
import csv, hashlib, io, json, math, statistics

V = Path(__file__).resolve().parents[2]
OUT = V / "out"
D = OUT / "review16"
R = OUT / "review10"
PC = OUT / "review21"
REG = OUT / "review22"
BASES = ("zero", "train_mean", "matched_mean")
MODELS = (
    "meshgraphnet",
    "meshgraphnet_ar",
    "transolver",
    "geotransolver",
    "figconvunet",
    "lite-5M",
    "lite-29M",
)
LABEL = dict(
    zip(
        MODELS,
        (
            "MGN",
            "MGN-AR",
            "Transolver",
            "GeoTransolver",
            "FIGConvUNet",
            "Crashtral lite-5M",
            "Crashtral lite-29M",
        ),
    )
)
SOURCES = {}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def raw(path):
    path = path.resolve()
    require(
        path.is_relative_to(OUT) and path.suffix in (".json", ".csv"), "records only"
    )
    buf = path.read_bytes()
    name = str(path.relative_to(V))
    digest = hashlib.sha256(buf).hexdigest()
    require(
        SOURCES.setdefault(name, digest) == digest,
        f"source changed during analysis: {name}",
    )
    return buf


def sha(path):
    return hashlib.sha256(raw(path)).hexdigest()


def read(path):
    return json.loads(raw(path))


def rows(path):
    return list(csv.DictReader(io.StringIO(raw(path).decode("utf-8-sig"))))


def index(lines, key):
    data = {row[key]: row for row in lines}
    require(len(data) == len(lines), "duplicate " + key)
    return data


def close(a, b):
    require(
        math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10),
        f"mismatch {a} vs {b}",
    )


def reduction(start, final):
    require(
        math.isfinite(start) and start > 0 and math.isfinite(final) and final >= 0,
        "undefined relative change",
    )
    return 100 * (start - final) / start


def curve(result):
    require(
        result["spec"]["role"] == "main"
        and result["updates"] == result["samples"] == 8000,
        "not an 8k main",
    )
    tr = result["trace"]
    require(
        [v["step"] for v in tr] == list(range(200, 8001, 200)),
        "incomplete or repeated validation interval",
    )
    y = {v["step"]: float(v["relative_pct"]) for v in tr}
    require(all(math.isfinite(a) and a >= 0 for a in y.values()), "invalid saved curve")
    close(y[8000], result["relative_pct"])
    close(tr[-1]["rmse_mm"], result["rmse_mm"])
    return dict(
        v6000=y[6000],
        v7000=y[7000],
        v8000=y[8000],
        v7800=y[7800],
        drop2000=reduction(y[6000], y[8000]),
        drop1000=reduction(y[7000], y[8000]),
        best_step=min(y, key=y.get),
        best_pct=min(y.values()),
        convergence=result["convergence"],
    )


def groups(table, ex):
    # Arithmetic means of already scored cases, never field-based scoring.
    by = {}
    for label in BASES:
        by[label] = index([v for v in table if v["model"] == label], "id")
    require(
        len(table) == 3 * len(by["zero"]) > 0, "missing or unrecognized baseline row"
    )
    for label, g in by.items():
        require(g.keys() == by["zero"].keys(), "baseline case mismatch")
        for rid, r in g.items():
            ref = by["zero"][rid]
            require(
                r["ex"] == ex and int(ref["components"]) == int(r["components"]) > 0,
                "component mismatch",
            )
            close(r["ref_mm2"], ref["ref_mm2"])
            for metric in ("relative_pct", "rmse_mm"):
                require(
                    math.isfinite(float(r[metric])) and float(r[metric]) >= 0,
                    "invalid saved score",
                )
            close(ref["relative_pct"], 100)
    return by


def baseline(ex):
    p = D / "baselines" / ex
    manifest = read(p / "verified.json")
    require(
        sha(p / "cases.csv") == manifest["details"]
        and sha(p / "features.csv") == manifest["features"],
        "baseline digest",
    )
    data = groups(rows(p / "cases.csv"), ex)
    features = index(rows(p / "features.csv"), "id")
    require(
        len(data["zero"]) == manifest["val"]
        and len(features) == manifest["train"] + manifest["val"],
        "split size",
    )
    summary = dict(
        cases=manifest["val"], train=manifest["train"], exact=manifest["exact"]
    )
    for label, line in data.items():
        summary[label] = statistics.mean(
            float(r["relative_pct"]) for r in line.values()
        )
        summary[label + "_mm"] = statistics.mean(
            float(r["rmse_mm"]) for r in line.values()
        )
        close(summary[label], manifest["scores"][label])
    return summary, data, features


def verify_cases(result, by, features, step_ms):
    got = index(result["validation"], "id")
    require(got.keys() == by["zero"].keys(), "different validation split")
    scale = 4 if step_ms == 0.5 else 1
    for rid, r in got.items():
        b = by["zero"][rid]
        require(r["frames"] == scale * int(features[rid]["frames"]), "validation clock")
        require(r["components"] == scale * int(b["components"]), "mask size")
        if scale == 1:
            close(r["ref_mm2"], b["ref_mm2"])


def join_result(result, score, source, machine, old=False):
    s = result["spec"]
    ex = s["ex"]
    stats, groups_by_id, features = baseline(ex)
    dt = 0.5 if old and s["model"] != "meshgraphnet_ar" else 2
    if s["track"] not in ("p1_dynamic", "p2_collision"):
        dt = None
    verify_cases(result, groups_by_id, features, dt)
    require(score["model"] == s["model"] and score["ex"] == ex, "score identity")
    for label in BASES:
        close(stats[label], score[label])
    if not old:
        require(
            score["config"] == result["config_sha256"] and score["id"] == s["id"],
            "score config",
        )
        require(
            score["baseline"] == sha(D / "baselines" / ex / "verified.json"),
            "baseline identity",
        )
        close(result["relative_pct"], score["case_pct"])
        close(result["rmse_mm"], score["case_mm"])
    return dict(
        id=s["id"],
        ex=ex,
        track=s["track"],
        model=s["model"],
        machine=machine,
        scope="excluded" if old else "current",
        curve_ms=dt,
        **curve(result),
        common_pct=float(score["case_pct"]),
        common_mm=float(score["case_mm"]),
        **stats,
        source=str(source.relative_to(V)),
        sha256=sha(source),
        code=result["commit"],
        config=result["config_sha256"],
    )


def validate_detail(path, score):
    # Compare stored scalar cases to the stored summary. No predictions or labels are loaded.
    by_model = {}
    for case in rows(path):
        require(case["ex"] == score["ex"], "case example")
        model = case["model"]
        cases = by_model.setdefault(model, {})
        require(case["id"] not in cases, "duplicate scored case")
        cases[case["id"]] = case
    require(set(by_model) == {score["model"], *BASES}, "missing reference scores")
    actual = by_model[score["model"]]
    for label, entries in by_model.items():
        require(entries.keys() == actual.keys(), "case score split")
        for rid, v in entries.items():
            require(v["components"] == actual[rid]["components"], "score size")
            close(v["ref_mm2"], actual[rid]["ref_mm2"])
        close(
            statistics.mean(float(x["relative_pct"]) for x in entries.values()),
            score[label] if label in BASES else score["case_pct"],
        )
    close(
        statistics.mean(float(x["rmse_mm"]) for x in actual.values()), score["case_mm"]
    )


def current(registry_path=REG / "validation.csv"):
    output = []
    registry = index(rows(registry_path), "id")
    for key, ref in registry.items():
        path = REG / "runs" / key
        machine = ref["machine"]
        job = read(path / "run.json")
        require(
            job["machine"] == machine
            and ref["split"] == "validation"
            and ref["independent"] == "False",
            "machine/split",
        )
        require(
            job["spec"]["id"] == key
            and ref["role"] == "main"
            and int(ref["updates"]) == 8000,
            "run identity",
        )
        if machine == "RTX3060":
            d = PC / key
            proof = read(d / "verified.json")
            source = d / "result.json"
            require(sha(source) == proof["result"], "returned result hash")
            score = proof["scored"]
            detail = d / "fields.scored.csv"
        else:
            require(machine == "Kaggle T4", "unknown machine")
            d = R / job["wave"]
            proof = read(d / "verified.json")
            require(
                sha(d / "scored.csv") == proof["scored"]
                and sha(d / "validation.csv") == proof["original"],
                "wave receipt",
            )
            source = d / "received" / (key + ".json")
            score = index(rows(d / "scored.csv"), "id")[key]
            detail = source.with_suffix(".fields.scored.csv")
        result = read(source)
        require(
            result["spec"] == job["spec"]
            and result["config_sha256"] == ref["config_sha256"],
            "different run",
        )
        require(
            result["run_id"] == ref["run_id"] and result["commit"] == ref["commit"],
            "provenance",
        )
        require(
            sha(detail) == score["detail"] == ref["metrics_sha256"],
            "stored case scores",
        )
        validate_detail(detail, score)
        close(score["case_pct"], ref["case_pct"])
        close(score["case_mm"], ref["case_mm"])
        output.append(
            dict(join_result(result, score, source, machine), verified_at=proof["at"])
        )
    return ordered(output)


def archived():
    # v10's direct-model training curves are 0.5 ms. Their later 2 ms endpoints
    # are displayed separately, never spliced into those native curves.
    excluded = index(rows(D / "excluded.csv"), "id")
    a = OUT / "review15/scored"
    receipts = read(a / "receipt.json")
    require(
        receipts["complete"]
        and receipts["certified"] == 21
        and receipts["split"] == "val",
        "review15 receipt",
    )
    require(
        sha(a / "summary.csv") == receipts["digests"]["summary.csv"], "review15 scores"
    )
    require(
        sha(a / "cases.csv") == receipts["digests"]["cases.csv"],
        "review15 case receipt",
    )
    matched = [
        v
        for v in rows(a / "cases.csv")
        if v["model"] == "matched_mean" and v["ex"] == "E03"
    ]
    references = baseline("E03")[1]["matched_mean"]
    require(index(matched, "id").keys() == references.keys(), "matched E03 split")
    for v in matched:
        close(v["relative_pct"], references[v["id"]]["relative_pct"])
    samples = [int(v["training_count"]) for v in matched]
    require((min(samples), max(samples)) == (1, 5), "E03 matching range")
    old = {(r["ex"], r["model"]): r for r in rows(a / "summary.csv")}
    out = []
    for name in ("plate", "rail", "bend", "front"):
        d = R / ("cae-main-" + name + "-v10")
        w = sha(d / "validation.csv")
        require(w == read(d / "verified.json")["sha"], "v10 receipt")
        if name in ("plate", "rail"):
            archived_dir = D / "legacy" / d.name
            proof = read(archived_dir / "verified.json")
            require(proof["source"] == w and not proof["citation"], "v10 exclusions")
            replays = index(rows(archived_dir / "summary.csv"), "id")
        for v in rows(d / "validation.csv"):
            key = v["id"]
            item = excluded[key]
            require(
                item["citation"] == "False"
                and item["source"] == w
                and item["wave"] == name,
                "exclusion register",
            )
            p = d / "received" / (key + ".json")
            run = read(p)
            require(
                run["spec"]["id"] == key
                and run["checkpoint_sha256"] == item["checkpoint"],
                "legacy identity",
            )
            close(run["relative_pct"], v["relative_pct"])
            if name in ("plate", "rail"):
                score = replays[key]
                validate_detail(archived_dir / (key + ".fields.scored.csv"), score)
                require(
                    sha(archived_dir / (key + ".fields.scored.csv")) == score["detail"],
                    "archived detail",
                )
            else:
                e = v["ex"]
                score = dict(old[e, v["model"]])
                require(
                    score["certified"] == "True" and sha(p) == score["source"],
                    "archived source",
                )
                close(score["original_pct"], run["relative_pct"])
                score.update({label: old[e, label]["case_pct"] for label in BASES})
            out.append(join_result(run, score, p, "Kaggle T4", True))
    require(
        set(index(out, "id")) == set(excluded) and len(out) == 49, "incomplete archive"
    )
    return ordered(out)


def ordered(items):
    return sorted(items, key=lambda v: (v["track"], v["ex"], MODELS.index(v["model"])))
