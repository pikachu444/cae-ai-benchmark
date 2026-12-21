"""Recover validation predictions only. Never call update or load the test partition."""

from context import V, rd, sha, dump, rows, now, commit
from dynamic10 import Dynamic, load_case
import torch
import os
import sys
import gc
import subprocess
import traceback
from pathlib import Path

R = V / "out/review10"
OUT = V / "out/review15"
DATA = V / "out/review9/prepared"
TAG = "2f800bc07b39c3ad4a6424692225a6a0e5752fc6"
EX = ("E03", "E07", "E10")
MODELS = (
    "lite-29M",
    "lite-5M",
    "geotransolver",
    "meshgraphnet_ar",
    "transolver",
    "meshgraphnet",
    "figconvunet",
)


def receipts():
    found = {}
    for wave in ("bend", "front"):
        d = R / f"cae-main-{wave}-v10"
        assert sha(d / "validation.csv") == rd(d / "verified.json")["sha"]
        for row in rows(d / "validation.csv"):
            key = row["ex"], row["model"]
            name = d / "received" / row["id"]
            result = rd(name.with_suffix(".json"))
            assert (
                result["spec"]["id"] == row["id"] == f"p1_dynamic-{key[1]}-{key[0]}-s41"
            )
            assert key not in found and result["updates"] == 8000
            assert row["checkpoint_sha256"] == result["checkpoint_sha256"]
            assert result["config_sha256"] == row["config_sha256"]
            assert result["commit"] == row["commit"]
            found[key] = name, result
    assert set(found) == {(e, m) for m in MODELS for e in EX}
    return found


def predict(name, result, ready):
    spec = result["spec"]
    ex = spec["ex"]
    weights = name.with_suffix(".pt")
    assert sha(weights) == result["checkpoint_sha256"]
    saved = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    assert saved["updates"] == 8000 and saved["spec"] == spec
    for key in ("session", "config_sha256", "commit", "run_id"):
        assert saved[key] == result[key]
    assert sha(DATA / (ex + ".pt")) == ready[ex + ".pt"]
    model = Dynamic(DATA, spec, "cpu")
    model.model.load_state_dict(saved["state"], strict=True)
    model.model.eval()
    assert [r["id"] for r in result["validation"]] == model.meta["val"]
    output = OUT / "fields" / spec["id"]
    output.mkdir(exist_ok=True, parents=True)
    digest = {}
    for rid in model.meta["val"]:
        assert sha(DATA / (rid + ".pt")) == ready[rid + ".pt"]
        path = output / (rid + ".pt")
        if not path.exists():
            a = load_case(DATA, rid)
            # No future labels (or even frame zero) supplied to the model.
            a["targets"] = {}
            pred = model.prediction(a, lambda: None).cpu().contiguous()
            assert torch.isfinite(pred).all()
            index = torch.arange(
                4 if model.ar else 1, len(a["time"]), 4 if model.ar else 1
            )
            assert pred.shape == (len(index), len(a["mesh"].coords), 3)
            torch.save(
                dict(
                    displacement_mm=pred,
                    time_ms=a["time"][index],
                    checkpoint=result["checkpoint_sha256"],
                    input=ready[rid + ".pt"],
                    frames=index,
                    rid=rid,
                ),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
        digest[rid] = sha(path)
        print(now(), spec["id"], rid, flush=True)
    dump(
        output / "receipt.json",
        dict(
            source=sha(name.with_suffix(".json")),
            files=digest,
            finished=now(),
            checkpoint=result["checkpoint_sha256"],
            empty_targets=True,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert (
        __debug__
        and subprocess.check_output(
            ["git", "rev-parse", "train-v2-main"], text=True
        ).strip()
        == TAG
    )
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            TAG,
            "--",
            "src",
            "conf",
            ":(exclude)src/evidence10.py",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    ready = rd(DATA / "ready.json")
    jobs = receipts()
    group = sys.argv[1:]
    dump(
        OUT / ("run-" + "_".join(group) + ".json"),
        dict(
            start=now(),
            commit=commit(),
            model=TAG,
            code=sha(__file__),
            config=sha(V / "conf/decision_v10.json"),
            data=sha(DATA / "ready.json"),
            models=group,
            device="cpu",
            torch=str(torch.__version__),
        ),
    )
    for model in group:
        for ex in EX:
            try:
                predict(*jobs[ex, model], ready)
            except Exception:
                traceback.print_exc()
            gc.collect()
