"""CPU only. Compare teacher-forced next positions with the existing closed-loop receipt at dt=2 ms."""

import math, statistics, sys, torch
from context import V, rd, rows, sha, table, dump, record
from ar9 import pair
from pilot9 import Trial, load_case
from nemo8.autoregressive import targets
from protocol7 import json_sha

R = V / "out/review9"
OUT = V / "out/review10/ar"
torch.set_num_threads(1)


def compare(truth, pred):
    d = pred.double() - truth.double()
    return dict(
        rmse_mm=float(d.square().mean().sqrt()),
        rel_pct=float(100 * d.norm() / truth.double().norm()),
    )


@torch.inference_mode()
def diagnose(tag):
    main = tag.startswith("p1_dynamic-")
    if main:
        from roster10 import R as parent, slug
        from dynamic10 import Dynamic

        ex = tag.split("-")[-2]
        assert (
            ex in ("E03", "E07", "E10")
            and tag == f"p1_dynamic-meshgraphnet_ar-{ex}-s41"
        )
        root = parent / slug("front" if ex == "E10" else "bend")
        assert rd(root / "verified.json")["sha"] == sha(root / "validation.csv")
        path = root / "received" / (tag + ".pt")
        receipt = path.with_suffix(".json")
        assert sha(path) == rd(receipt)["checkpoint_sha256"]
    elif tag == "baseline":
        root = R / "cae-p1-search-shared-v9"
        path = root / "received/gpu0/last.pt"
        receipt = R / "carry/meshgraphnet_ar-E10-2.json"
    else:
        root = V / "out/review10/cae-p1-expand-v10"
        path = root / "received" / (tag + ".pt")
        receipt = path.with_suffix(".json")
    original = rd(receipt)
    state = torch.load(path, map_location="cpu", weights_only=True)
    job = state["spec"]
    assert (
        job == original["spec"]
        and job["model"] == "meshgraphnet_ar"
        and state["updates"] == (8000 if main else 800)
    )
    assert (
        state["config_sha256"]
        == original["config_sha256"]
        == json_sha([rd(root / "run.json")["config"]["plan"], job])
    )
    assert state["session"] == original["session"]
    dest = OUT / tag
    record(
        dest,
        dict(
            spec=job,
            weights=sha(path),
            receipt=sha(receipt),
            split=sha(R / "prepared/ready.json"),
            dt_ms=2,
            updates=0,
        ),
    )
    t = (Dynamic if main else Trial)(R / "prepared", job, "cpu")
    t.model.load_state_dict(state["state"], strict=True)
    t.model.eval()
    per_case = []
    for rid, rec in zip(t.meta["val"], original["validation"], strict=True):
        assert rid == rec["id"]
        a = load_case(t.root, rid)
        g = a["ar"]
        u = a["targets"]["displacement"]
        mask = g["body"]
        assert not (mask & g["moving"]).any()
        assert u[:, ~g["free"]].abs().max() < 1.0e-3
        assert (a["time"][::4].diff() - 2).abs().max() < 0.01
        assert u[0].abs().max() < 0.0001
        steps = t.horizon // 4
        teacher = []
        closed = []
        frames = []
        raw = dict(previous=g["before"], current=g["reference"])
        for j in range(steps):
            real = pair(g, u, j)
            future = real.pop("future")
            # Check second-difference sign, inverse integration, and frame indexing.
            oracle = (
                2 * real["current"]
                - real["previous"]
                + targets(real["previous"], real["current"], future)
            )
            assert ((oracle - future) * g["scale"]).abs().max() < 0.0005

            def advance(r):
                nx, _ = t.model.advance(r, t.cal)
                v = nx - g["reference"]
                v[g["moving"], 2] = v[g["moving"], 2].mean()
                return v

            v = advance(real)
            w = advance(dict(g, **raw)) if j else v
            raw = dict(previous=raw["current"], current=g["reference"] + w)
            teacher.append((v * g["scale"])[mask])
            closed.append((w * g["scale"])[mask])
            truth = u[4 * (j + 1), mask]
            frames.append(
                dict(
                    ms=2 * (j + 1),
                    teacher=compare(truth, teacher[-1]),
                    rollout=compare(truth, closed[-1]),
                )
            )
        target = u[4::4, mask]
        teacher = compare(target, torch.stack(teacher))
        closed = compare(target, torch.stack(closed))
        row = dict(
            id=rid,
            dt_ms=2,
            one=teacher,
            roll=closed,
            frames=frames,
            receipt_rel_pct=rec["rel_pct"],
            delta_pp=closed["rel_pct"] - rec["rel_pct"],
        )
        dump(dest / (rid + ".json"), row)
        per_case.append(row)
        print(rid, teacher, closed, row["delta_pp"], flush=True)
    agg = {
        mode: {
            k: statistics.mean(r[mode][k] for r in per_case)
            for k in ("rel_pct", "rmse_mm")
        }
        for mode in ("one", "roll")
    }
    for key, index in (("first", 0), ("last", -1)):
        agg[key] = {
            k: statistics.mean(r["frames"][index][k]["rmse_mm"] for r in per_case)
            for k in ("teacher", "rollout")
        }
    agg.update(
        cases=len(per_case),
        max_replay_delta_pp=max(abs(r["delta_pp"]) for r in per_case),
    )
    dump(dest / "summary.json", agg)
    print(agg, flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key.endswith("-w1-0"):
            folder = OUT.parent / "cae-p1-expand-v10"
            lr = rd(folder / "verified.json")["selected"]["meshgraphnet_ar"]["rate"]
            extra = key.replace("-w1-", "-w2-")
            evidence = folder / "received" / (extra + ".json")
            if evidence.exists() and rd(evidence)["spec"]["rate"] == lr:
                key = extra
        diagnose(key)
