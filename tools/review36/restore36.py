"""Reconstruct a scaled GeoTransolver from the signed development run.

The forward hook is not serialized by state_dict. Always verify the saved
manifest and restore both transformations before loading model weights.
"""

import hashlib
import sys

import torch

from policy36 import ROOT as D, GEO, TASKS, key
from context import rd, V, sha, dump, now, commit
from replay36 import data, field_diff, bind
from unit36 import set_unit


def unit(spec, app, manifest):
    ex, name = spec["ex"], spec["id"]
    assert spec["model"] == GEO and app["jobs"] == {name: spec}
    meta = app["examples"][ex]
    assert not set(meta["train"]).intersection(meta["val"])
    if spec["role"] == "comparison":
        config = app["experiment"]
        assert name == key(ex, spec["seed"], config["arm"])
        assert config["data"] == meta["files"][ex+".pt"]
        assert config["scale"] == rd(D/"signal"/(ex+".json"))["scale"]
        assert sha(manifest) == rd(D/"prepared.json")["tasks"][name]
        return config["scale"] if config["arm"] == "rms" else 1.0
    assert spec["role"] == "main" and name.startswith("rms36-")
    revision = app["target36_revision"]
    assert sha(D/"decision.json") == revision["decision"]
    assert rd(D/"decision.json")["decision"] == "adopt"
    profiles = D/"units/training.json"
    assert sha(profiles) == revision["units"]
    profile = rd(profiles)[ex]
    assert profile == app["target36"][ex]
    assert profile["train_ids"] == meta["train"]
    assert profile["data"] == meta["files"][ex+".pt"]
    return profile["scale"]


def restore(work, manifest):
    from shell16 import Shell16

    rec = rd(work/"verified.json")
    job, app = rd(work/"run.json"), rd(manifest)
    assert sha(work/"run.json") == rec["config"] and job["manifest"] == sha(manifest)
    assert rec["result"] == sha(work/"result.json")
    result = rd(work/"result.json")
    assert rec["session"] == job["session"] == result["session"] == app["session"]
    assert result["run_id"] == job["run_id"]
    spec = job["spec"]
    factor = unit(spec, app, manifest)
    ex = spec["ex"]
    meta = app["examples"][ex]
    root = data(ex)
    assert sha(root/(ex+".pt")) == meta["files"][ex+".pt"]
    assert app["files"]["unit36.py"] == sha(V/"tools/review36/unit36.py")
    assert app["files"]["injection29.py"] == sha(V/"tools/review29/injection29.py")
    # Pilot seed only determined the initial state. Restore all trained
    # parameters strictly, using the identical original main architecture.
    cfg = app["experiment"]["reference"] if spec["role"] == "comparison" else spec
    if cfg["track"] in ("p1_dynamic", "p2_collision"):
        trial = Shell16(root, cfg, "cpu", meta["geometry"])
    else:
        from solid16 import Solid16
        trial = Solid16(root, cfg, "cpu")
    assert all(trial.meta[tag] == meta[tag] for tag in ("train","val"))
    bind(trial, cfg, app, meta)
    set_unit(trial.model.net, factor)
    path = work/"checkpoint.pt"
    assert sha(path) == result["checkpoint_sha256"]
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert saved["config_sha256"] == rec["config"] and saved["spec"] == spec
    assert saved["run_id"] == job["run_id"] and saved["updates"] == 8000
    trial.model.load_state_dict(saved["state"], strict=True)
    trial.model.eval()
    return trial, factor


@torch.inference_mode()
def check(work, manifest):
    t, factor = restore(work, manifest)
    path = work/"fields.pt"
    assert sha(path) == rd(work/"result.json")["fields_sha256"]
    fields = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert list(fields) == t.meta["val"]
    rid = t.meta["val"][0]
    meta = rd(manifest)["examples"][t.ex]
    assert sha(data(t.ex)/(rid+".pt")) == meta["files"][rid+".pt"]
    pred, _, mask = t.field(rid, lambda: None)
    assert fields[rid]["mask"] == hashlib.sha256(mask.numpy().tobytes()).hexdigest()
    delta = field_diff(pred, fields[rid]["u_mm"], mask)
    assert delta < 0.005 and t.samples == 0
    return dict(id=work.name, scale=factor, delta_mm=delta, split="validation", n=1,
                source=sha(__file__), verified=sha(work/"verified.json"), at=now(), code=commit())


if __name__ == "__main__":
    assert __debug__ and len(sys.argv)==2 and sys.argv[1] in ("--probes", "--main")
    torch.set_num_threads(1)
    folder = D/"restored"
    folder.mkdir(exist_ok=True)
    if sys.argv[1]=="--probes":
        items = [(D/"gpu"/key(*x), D/"gpu"/key(*x)/"manifest.json") for x in TASKS]
    else:
        items = [(V/"out/review21"/k, D/"main/claims"/k/"manifest.json")
                 for k in rd(D/"main/map.json").values()]
    for work, path in items:
        dest = folder/(work.name+".json")
        if not (work/"verified.json").exists():
            continue
        if dest.exists():
            assert rd(dest)["verified"]==sha(work/"verified.json")
            continue
        receipt = check(work, path)
        dump(dest, receipt)
        print(work.name, receipt["delta_mm"], flush=True)
