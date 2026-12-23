"""Restore one-shot units with strict provenance. Read development packs only."""

import hashlib
import sys

import torch

from context import V, commit, dump, now, rd, sha
from local16 import data
from method29 import bind
from policy37 import D, PIN, RATES, TASKS, key, protocol
from shell16 import Shell16
from unit37 import install

UNITS = V / "out/review36/units/training.json"


def parameters(app, manifest, spec):
    """Return the reference architecture and the multiplier absent from state_dict."""
    ex, model, name = spec["ex"], spec["model"], spec["id"]
    assert app["jobs"] == {name: spec} and spec["rate"] == RATES[model]
    assert spec["track"] in ("p1_dynamic", "p2_collision")
    meta = app["examples"][ex]
    assert set(meta["train"]).isdisjoint(meta["val"])
    assert set(meta["files"]) == {i + ".pt" for i in [ex, *meta["train"], *meta["val"]]}
    profile = rd(UNITS)[ex]
    assert profile["train_ids"] == meta["train"] and not profile["solid"]
    assert profile["data"] == meta["files"][ex + ".pt"]
    assert app["files"]["unit37.py"] == sha(V / "tools/review37/unit37.py")
    if spec["role"] == "comparison":
        exp = app["experiment"]
        assert name == key(model, ex, spec["seed"], exp["arm"])
        assert sha(manifest) == rd(D / "prepared.json")["tasks"][name]
        assert exp["rule"] == PIN and exp["data"] == profile["data"]
        assert exp["scale"] == profile["scale"]
        # Reference builds the same shapes for both seeds. All weights are replaced.
        ref = exp["reference"]
        assert spec == dict(ref, id=name, seed=spec["seed"], role="comparison")
        return ref, profile["scale"] if exp["arm"] == "rms" else 1.0

    assert spec["role"] == "main" and name.startswith("rms37-")
    revision = app["revision37"]
    assert revision["rule"] == PIN and revision["units"] == sha(UNITS)
    decision = D / (model + ".decision.json")
    assert sha(decision) == revision["decision"] and rd(decision)["decision"] == "adopt"
    assert app["output_units37"][ex] == profile
    return spec, profile["scale"]


def restore(work, manifest):
    protocol()
    job, app = rd(work / "run.json"), rd(manifest)
    proof, result = rd(work / "verified.json"), rd(work / "result.json")
    assert sha(manifest) == job["manifest"] and job["spec"]["id"] == work.name
    assert sha(work / "run.json") == proof["config"] == result["config_sha256"]
    assert sha(work / "result.json") == proof["result"]
    assert proof["session"] == app["session"] == job["session"] == result["session"]
    assert job["spec"] == result["spec"] and job["run_id"] == result["run_id"]
    assert proof["scored"]["split"] == "validation"
    cfg, scale = parameters(app, manifest, job["spec"])
    ex = cfg["ex"]
    meta = app["examples"][ex]
    assert sha(data(ex) / (ex + ".pt")) == meta["files"][ex + ".pt"]
    for script in ("method29.py", "injection29.py"):
        assert app["files"][script] == sha(V / "tools/review29" / script)
    for script in ("shell16.py", "shared16.py"):
        assert app["files"]["package/src/" + script] == sha(V / "tools/review16" / script)
    path = work / "checkpoint.pt"
    assert sha(path) == result["checkpoint_sha256"]
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert all(saved[k] == result[k] for k in ("config_sha256", "spec", "run_id", "updates"))
    assert saved["updates"] == 8000
    trial = Shell16(data(ex), cfg, "cpu", meta["geometry"])
    assert all(trial.meta[k] == meta[k] for k in ("train", "val"))
    bind(trial, cfg, app, meta)
    install(trial.model, scale)
    trial.model.load_state_dict(saved["state"], strict=True)
    trial.model.eval()
    return trial, scale


@torch.inference_mode()
def check(work, manifest):
    trial, scale = restore(work, manifest)
    path = work / "fields.pt"
    result = rd(work / "result.json")
    assert sha(path) == result["fields_sha256"]
    fields = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert list(fields) == trial.meta["val"]
    files = rd(manifest)["examples"][trial.ex]["files"]
    worst = 0.0
    for rid in trial.meta["val"]:
        assert sha(data(trial.ex) / (rid + ".pt")) == files[rid + ".pt"]
        pred, _, mask = trial.field(rid, lambda: None)
        reference = fields[rid]
        assert reference["config"] == result["config_sha256"]
        assert reference["mask"] == hashlib.sha256(mask.numpy().tobytes()).hexdigest()
        assert reference["ticks"] == list(range(2, 2 * len(pred) + 1, 2))
        assert pred.shape == reference["u_mm"].shape
        delta = float((pred[:, mask] - reference["u_mm"][:, mask]).abs().max())
        assert delta < 0.005, (rid, delta)
        worst = max(worst, delta)
    assert fields and trial.samples == 0
    return dict(id=work.name, scale=scale, delta_mm=worst, split="validation", n=len(fields),
                source=sha(__file__), verified=sha(work / "verified.json"), at=now(), code=commit())


def paths():
    for task in TASKS:
        work = D / "gpu" / key(*task)
        if (work / "receipt.json").exists():
            assert rd(work / "receipt.json")["proof"] == sha(work / "verified.json")
            yield work, work / "manifest.json"
    for model in RATES:
        base = D / ("main-" + model)
        if (base / "signed.json").exists():
            assert rd(base / "signed.json")["files"]["map.json"] == sha(base / "map.json")
            for name in rd(base / "map.json").values():
                job = rd(base / "owners.json")["jobs"][name]
                if job["stage"] in ("verified", "investigate"):
                    work = V / "out/review21" / name
                    assert job["score"]["verified"] == sha(work / "verified.json")
                    yield work, base / "claims" / name / "manifest.json"


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--validation-only"]
    torch.set_num_threads(1)
    folder = D / "restored"
    folder.mkdir(exist_ok=True)
    for work, manifest in paths():
        dest = folder / (work.name + ".json")
        if dest.exists():
            assert rd(dest)["verified"] == sha(work / "verified.json")
            continue
        receipt = check(work, manifest)
        dump(dest, receipt)
        print(work.name, receipt["n"], receipt["delta_mm"], flush=True)
