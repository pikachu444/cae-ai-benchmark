"""Replay a frozen v16 checkpoint at the original v9/10 times for gate A only."""

import math
import statistics
import sys

import torch
from baselines16 import digest, metric
from compare import AR, POLICY, B, historical
from gate16 import PILOT, SEARCH, R, read_scores
from local16 import data
from shell16 import Shell16

from context import V, commit, dump, now, rd, rows, sha, table


@torch.inference_mode()
def replay(root, row):
    path = root / "received"
    model, ex = row["model"], row["ex"]
    trial = row["id"]
    entry = rd(path / (trial + ".json"))
    original = path / (trial + ".fields.pt")
    assert sha(original) == row["fields"] == entry["fields_sha256"]
    assert entry["config_sha256"] == row["config"]
    assert entry["updates"] == 800 == entry["spec"]["updates"]
    p = path / (trial + ".pt")
    assert sha(p) == entry["checkpoint_sha256"]
    ckpt = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    assert ckpt["config_sha256"] == row["config"] and ckpt["updates"] == 800
    assert ckpt["spec"] == entry["spec"]
    field = torch.load(original, weights_only=True, mmap=True, map_location="cpu")
    net = Shell16(data(ex), entry["spec"], "cpu", {})
    net.model.load_state_dict(ckpt["state"], strict=True)
    net.model.eval()
    assert list(field) == net.meta["val"] and not net.samples
    values = []
    for rid in net.meta["val"]:
        a = net.case(rid)
        truth = a.pop("targets")["displacement"]
        a["targets"] = {}
        mask = a["ar"]["body"]
        assert digest(mask) == field[rid]["mask"]
        gpu = field[rid]["u_mm"]
        if model == AR:
            # Same saved 2 ms rollout. No interpolation or teacher forcing.
            estimate, target, overlap = gpu, truth[4::4], gpu
        else:
            estimate, target = net.prediction(a, lambda: None), truth[1:]
            overlap = estimate[3::4]
        observed = metric(overlap, gpu, mask)["relative_pct"]
        # This bound is in percent of the T4 prediction norm, not in percentage points.
        assert observed < 0.25, (trial, rid, observed)
        values.append(
            dict(
                id=rid,
                frames=len(target),
                device_pct=observed,
                **metric(estimate, target, mask),
            )
        )
    return values


def run(wave, row, old):
    prefix = B / "native" / row["id"]
    meta = prefix.with_suffix(".json")
    detail = prefix.with_suffix(".csv")
    if meta.exists():
        note = rd(meta)
        assert note["code"] == sha(__file__) and note["policy"] == sha(POLICY)
        assert note["fields"] == row["fields"] and note["details"] == sha(detail)
        return
    previous = rd(V / old["source"])
    values = replay(R / wave, row)
    for x, y in zip(values, previous["validation"], strict=True):
        assert x["id"] == y["id"] and x["frames"] == y["frames"]
    score = statistics.mean(r["relative_pct"] for r in values)
    assert math.isfinite(score)
    table(detail, values)
    dump(
        meta,
        dict(
            at=now(),
            commit=commit(),
            code=sha(__file__),
            policy=sha(POLICY),
            config=row["config"],
            fields=row["fields"],
            updates=800,
            historical=old,
            before=old["score"],
            after=score,
            details=sha(detail),
            max_device_pct=max(v["device_pct"] for v in values),
        ),
    )
    print(now(), row["id"], old["score"], score, flush=True)


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    grid = historical()
    chosen = None if sys.argv[1:] == ["initial"] else rd(B / sys.argv[1])["rates"]
    for wave in [PILOT, SEARCH, "cae-v16-edge"]:
        if not (R / wave / "verified.json").exists():
            continue
        for r in sorted(read_scores(wave), key=lambda x: x["model"] == "geotransolver"):
            model, lr = r["model"], float(r["rate"])
            if chosen is not None and chosen.get(model) != lr:
                continue
            old = grid.get((model, lr, r["ex"]))
            if old:
                run(wave, r, old)
