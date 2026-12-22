"""Independent re-reads, using the shared scorer. Never invokes a solver."""

from context import V, sha, rd, now, dump, rows, table, record
import sys
import numpy as np
from phone33 import D as PHONE, BASE, B, roster
from replay33 import D as REPLAY, OLD, roster as dynamic_roster
from impact32 import dynamic
from body32 import field, measure
from response32 import peak

D = V / "out/review33"


def interval(values):
    values = np.asarray(values, float)
    rng = np.random.default_rng(41)
    lo, hi = np.percentile(
        values[rng.integers(0, len(values), (10000, len(values)))].mean(1), [2.5, 97.5]
    )
    return [float(values.mean()), float(lo), float(hi)]


def shared():
    sys.path.insert(0, str(V / "tools/review15"))
    from score import metric
    import torch

    torch.set_num_threads(1)
    return metric, torch


def static_check():
    metric, torch = shared()
    report = []
    sources = BASE / "out/neural10/phone"
    ready = rd(sources / "ready.json")
    assert rd(PHONE / "finished.json")["sha"] == sha(PHONE / "validation.csv")
    for r in roster():
        k = r["key"]
        item = rd(PHONE / k / "done.json")
        field_file = PHONE / k / "prediction.npz"
        assert item["sha"] == sha(field_file)
        raw = BASE / r["path"]
        assert sha(raw / "u.npz") == r["disp"]
        truth = np.load(raw / "u.npz")["u"]
        assert ready[k + ".pt"] == sha(sources / (k + ".pt"))
        packaged = torch.load(
            sources / (k + ".pt"), map_location="cpu", weights_only=True
        )["u"]
        assert np.array_equal(packaged.numpy(), truth.astype(np.float32))
        prediction = np.load(field_file)["u"]
        mask = torch.ones(len(truth), dtype=torch.bool)
        score = metric(torch.from_numpy(prediction[None]), packaged[None], mask)
        np.testing.assert_allclose(
            score["relative_pct"], item["relative_pct"], atol=1e-5, rtol=0
        )
        assert score["components"] == item["components"]
        for b in rows(B / "cases.csv"):
            if b["id"] == k:
                np.testing.assert_allclose(
                    score["ref_mm2"], float(b["ref_mm2"]), rtol=1e-12
                )
                assert item[b["model"]] == float(b["relative_pct"])
        with np.load(raw / "mesh.npz") as data:
            assert (
                not prediction[data["edge"] - 1].any()
                and not prediction[data["sym"] - 1, 0].any()
            )
            panel = np.unique(data["PANEL"]) - 1
        c = np.abs(truth[panel, 2]).max()
        h = np.abs(prediction[panel, 2]).max()
        assert (
            abs(c - float(r["panel_mm"])) < 1e-9 and abs(h - item["panel_mm"]) < 1e-12
        )
        report.append(
            dict(
                key=k,
                layout=r["layout"],
                **score,
                panel_pred_mm=h,
                panel_ref_mm=c,
                delta_mm=h - c,
                zero=item["zero"],
                train_mean=item["train_mean"],
                matched_mean=item["matched_mean"],
                residual=item["residual"],
                sha=item["sha"],
                common_delta=score["relative_pct"] - item["relative_pct"],
            )
        )
    groups = {}
    for layout in ("A", "B", "all"):
        group = [r for r in report if layout == "all" or r["layout"] == layout]
        groups[layout] = {
            k: interval([r[k] for r in group])
            for k in [
                "relative_pct",
                "rmse_mm",
                "panel_pred_mm",
                "panel_ref_mm",
                "delta_mm",
                "zero",
                "train_mean",
                "matched_mean",
            ]
        }
        groups[layout].update(
            count=len(group),
            under=sum(int(r["delta_mm"] < 0) for r in group),
            better=sum(int(r["relative_pct"] < r["matched_mean"]) for r in group),
        )
    assert len(report) == 8
    return report, groups


def spaces():
    result = []
    for key in ["E8_train_0000", "E9_train_0000", *[r["key"] for r in roster()]]:
        record0 = rd(D / "diagnosis" / key / "done.json")
        assert record0["key"] == key
        assert record0["closure"] < 1e-6 and record0["solve_residual"] < 1e-6
        assert abs(record0["orthogonal_pct"] + record0["in_space_pct"] - 100) < 1.0e-4
        if key.startswith("G"):
            item = rd(PHONE / key / "done.json")
            assert (
                item["sha"] == record0["pred"]
                and abs(record0["relative_L2"] - item["relative_pct"]) < 1e-9
            )
        result.append(record0)
    return result, dict(
        phone={
            k: interval([r[k] for r in result[2:]])
            for k in ["orthogonal_pct", "interface_volume_pct", "interface_error_pct"]
        }
    )


def finish(whole, score, matched):
    if not whole:
        return "incomplete"
    return "passes" if score < matched else "insufficient"


def windows(fields, ref):
    """Disjoint intervals (0,10], (10,30], (30,60] with identical frame weights."""
    assert ref.shape[0] == 120
    scores = {}
    for label, pred in fields.items():
        assert pred.shape[0] == ref.shape[0]
        for a, b in ((0, 20), (20, 60), (60, 120)):
            err = pred[a:b] - ref[a:b]
            scores[f"{label}_{a // 2}_{b // 2}_mm"] = float(np.sqrt(np.mean(err * err)))
    return scores


def impact():
    assert sha(REPLAY / "results.csv") == rd(REPLAY / "finished.json")["sha"]
    records = {a["key"]: a for a in rows(REPLAY / "results.csv")}
    selected = dynamic_roster()
    assert len(records) == 4 and set(records) == set(selected)
    output = []
    for key, r in selected.items():
        rec = records[key]
        path = REPLAY / key
        ex = r["case"]
        prior = next(
            a for a in rows(OLD.parent / "body" / ex / "scores.csv") if a["key"] == key
        )
        out = dict(
            key=key,
            design=ex + r["layout"],
            stage=rec["state"],
            old=float(prior["model_rel_pct"]),
        )
        if rec["state"] in ("process_error", "cpu_limit", "stopped"):
            output.append(dict(**out, verdict="incomplete"))
            continue
        item = rd(path / "item.json")
        assert sha(path / (key + ".npz")) == item["result"] == rec["result"]
        assert item["cpu"] <= 3600
        out.update(
            stop_ms=item["stop_ms"],
            cpu=item["cpu"],
            sha=item["result"],
            ratio=item["ratio"],
            penetration_mm=item["platen_mm"],
            self_pct=100 * item["self_fraction"],
        )
        if item["state"] != "complete":
            output.append(dict(**out, verdict="incomplete"))
            continue
        assert item["stop_ms"] == 60.05 and item["frames"] == 120
        actual, _ = dynamic(r)
        mask, topology, truth = field(r)
        root = OLD.parent / "body" / ex
        info = rd(root / (key + ".json"))
        assert (
            sha(root / (key + ".npz")) == info["sha"]
            and topology == info["topology"]
            and key not in info["contributors"]
        )
        previous = OLD / "contact" / ex
        run = next(r for r in rows(previous / "results.csv") if r["key"] == key)
        assert run["state"] == "complete" and run["ref"] == item["ref"]
        assert sha(previous / (key + ".npz")) == run["result"]
        with (
            np.load(previous / (key + ".npz")) as before,
            np.load(path / (key + ".npz")) as pred,
            np.load(root / (key + ".npz")) as base,
        ):
            np.testing.assert_array_equal(
                pred["times"], np.r_[np.arange(121) * 0.5, 60.05]
            )
            np.testing.assert_array_equal(before["times"], pred["times"])
            previous_series = before["u"]
            older = previous_series[1:121, mask]
            assert np.array_equal(base["mask"], mask)
            series = pred["u"]
            y = series[1:121, mask]
            assert y.shape == truth.shape and np.isfinite(y).all()
            oldscore = measure(truth, older)
            assert abs(out["old"] - oldscore["rel_pct"]) < 1e-8
            out["old_rmse_mm"] = oldscore["rmse_mm"]
            out.update(
                windows(
                    dict(
                        old=older,
                        model=y,
                        zero=np.zeros_like(truth),
                        train=base["mean"],
                        matched=base["matched"],
                    ),
                    truth,
                )
            )
            for label, value in [
                ("zero", 0),
                ("train", base["mean"]),
                ("matched", base["matched"]),
                ("model", y),
            ]:
                score = measure(truth, value)
                out[label] = score["rel_pct"]
                if label != "model":
                    assert abs(out[label] - float(prior[label + "_rel_pct"])) < 1.0e-8
                else:
                    out["rmse_mm"] = score["rmse_mm"]
                    assert abs(out[label] - item["history_l2_pct"]) < 1.0e-8
        obs = BASE / "out/field10" / (key + ".npz")
        assert sha(obs) == item["ref"]
        tool = actual["node_part"] == 2
        out["old_peak_mm"], out["old_peak_ms"] = peak(
            previous_series[:121, tool, 2].mean(1)
        )
        out["peak_mm"], out["peak_ms"] = peak(series[:121, tool, 2].mean(1))
        with np.load(obs) as z:
            out["reference_mm"], out["reference_ms"] = peak(
                z["displacement"][:, tool, 2].mean(1)
            )
        out["verdict"] = finish(True, out["model"], out["matched"])
        output.append(out)
    return output, dict(eligible=all(r["verdict"] == "passes" for r in output))


def main(name):
    fn = {"phone": static_check, "spaces": spaces, "impact": impact}[name]
    values, info = fn()
    root = D / "verify" / name
    if (root / "finished.json").exists():
        saved = rd(root / "finished.json")
        assert saved["sha"] == sha(root / "results.csv") and info == saved["summary"]
        assert [{k: str(v) for k, v in r.items()} for r in values] == [
            {k: v for k, v in r.items() if v != ""} for r in rows(root / "results.csv")
        ]
    else:
        record(
            root,
            dict(
                kind=name,
                seed=41,
                bootstrap=10000,
                scorer=sha(V / "tools/review15/score.py"),
            ),
        )
        table(root / "results.csv", values)
        dump(
            root / "finished.json",
            dict(sha=sha(root / "results.csv"), at=now(), summary=info),
        )
    print(name, len(values), sha(root / "results.csv"))


if __name__ == "__main__":
    assert __debug__
    main(sys.argv[1])
