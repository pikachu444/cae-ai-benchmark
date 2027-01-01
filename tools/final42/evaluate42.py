"""Score a finished 24,000-update model again from its checkpoint.

    python evaluate42.py validation RUN APPLICATION CASES --out scores.json
    python evaluate42.py test       RUN APPLICATION CASES --out scores.json --release release.json

RUN holds checkpoint.pt and result.json. The model is rebuilt exactly as tools/followup/long42/entry.py does
and the last checkpoint is loaded; intermediate minima are never used. Validation repeats the recorded
validation errors, design by design. Test refuses to start without a release file that pins this code, the
rules, the checkpoint and the packed cases, and without a passed quality record for every design.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ["FINAL42_CODE"])  # the pinned training code; its hashes are in every application.json
sys.dont_write_bytecode = True
sys.path[:0] = [str(CODE), str(CODE / "package/src")]

import torch

SHELL = ("p1_dynamic", "p2_collision")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


read = lambda p: json.loads(Path(p).read_text(encoding="utf8"))


def need(ok, why):
    if not ok:
        raise SystemExit("REFUSED " + why)


def rebuild(app, spec, cases, device):
    """The construction part of entry.py child(), without schedules."""
    for name, h in app["files"].items():
        if name.startswith("package/") or name in ("adapt19.py", "injection29.py", "lazy20.py", "method29.py", "unit36.py", "unit37.py", "unit38.py"):
            need(sha(CODE / name) == h, "code differs from the training code: " + name)
    if not spec["model"].startswith("lite-"):
        import lazy20

        if "physicsnemo.models" not in sys.modules:
            lazy20.setup()
    import runner16
    from method29 import bind

    make = runner16.materialize
    if spec["model"] == "meshgraphnet_ar":
        import adapt19

        make = adapt19.factory(make)
    meta = app["examples"][spec["ex"]]
    trial = make(cases, spec, device, {"geometry": meta["geometry"]})
    need(all(trial.meta[k] == meta[k] for k in ("train", "val")), "split differs")
    bind(trial, spec, app, meta)
    if spec["id"].startswith("eq38-"):
        from unit38 import apply

        apply(trial, spec, app, meta)
    if spec["model"] == "geotransolver":
        from unit36 import set_unit

        # Static and phone runs carry no output factor (see entry.py and queue24.py of the run).
        if spec["id"].startswith("rms36-"):
            profile = app["target36"][spec["ex"]]
            need(meta["files"][spec["ex"] + ".pt"] == profile["data"] and profile["train_ids"] == meta["train"], "output factor")
            set_unit(trial.model.net, profile["scale"])
    return trial


def score(trial, ids):
    from metric15 import metric

    trial.model.eval()
    rows = []
    for rid in ids:
        begin = time.perf_counter()
        pred, truth, mask = trial.field(rid, lambda: None)
        s = metric(pred, truth, mask)
        rows.append(dict(id=rid, frames=len(truth), rel_pct=s.pop("relative_pct"), **s, seconds=time.perf_counter() - begin))
    return rows


def summary(rows):
    return dict(cases=len(rows), relative_pct=mean(r["rel_pct"] for r in rows), rmse_mm=mean(r["rmse_mm"] for r in rows))


def released(path, a, result):
    """The owner's approval, pinned. Nothing of the test designs is read before this returns."""
    need(path is not None, "test designs need a release file")
    r = read(path)
    need(r["split"] == "independent" and r["approved_by_owner"] is True, "not released by the owner")
    need(r["rules"] == sha(HERE / "RULES.md") and r["evaluate"] == sha(__file__), "rules or code changed after the release")
    job = r["runs"][result["id"]]
    need(job["checkpoint"] == result["checkpoint_sha256"] and job["application"] == sha(a.application), "another model")
    group = r["examples"][result["spec"]["ex"]]
    need(group["ids"] and len(set(group["ids"])) == len(group["ids"]), "test list")
    sys.path.insert(0, str(Path(os.environ["CAE_REPO"]) / "fe"))
    import gate

    gate.require(group["ids"])
    need(set(group["files"]) == {i + ".pt" for i in group["ids"]}, "packed cases")
    return group


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("split", choices=("validation", "test"))
    p.add_argument("run", type=Path)
    p.add_argument("application", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("--tests", type=Path, help="folder with the packed test designs")
    p.add_argument("--release", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(argv)
    need(not a.out.exists(), "already scored: " + str(a.out))
    torch.set_num_threads(a.threads)
    app, result = read(a.application), read(a.run / "result.json")
    spec = result["spec"]
    meta = app["examples"][spec["ex"]]
    need(result["updates"] == 24000 and app["jobs"][spec["id"]] == spec, "not a 24,000-update run of this application")
    group = released(a.release, a, result) if a.split == "test" else None
    need(sha(a.run / "checkpoint.pt") == result["checkpoint_sha256"], "checkpoint differs")
    ids = group["ids"] if group else meta["val"]
    known = [spec["ex"]] if group else [spec["ex"], *meta["val"]]
    for n in known:
        need(sha(a.cases / (n + ".pt")) == meta["files"][n + ".pt"], "data differs: " + n)
    trial = rebuild(app, spec, a.cases, a.device)
    saved = torch.load(a.run / "checkpoint.pt", map_location="cpu", weights_only=True)
    need(saved["updates"] == 24000 and saved["spec"] == spec, "checkpoint is not the last one")
    trial.model.load_state_dict(saved["state"], strict=True)
    if group:
        need(not set(ids) & set(meta["train"] + meta["val"]), "a test design was used in training or validation")
        need(all(sha(a.tests / n) == h for n, h in group["files"].items()), "packed test designs differ")
        trial.root = a.tests
        if spec["track"] in SHELL:
            trial.geometry = group["geometry"]
    rows = score(trial, ids)
    out = dict(id=result["id"], spec=spec, split=a.split, **summary(rows), designs=rows, device=a.device, torch=torch.__version__,
               checkpoint=result["checkpoint_sha256"], evaluate=sha(__file__))
    if not group:
        old = {r["id"]: r for r in result["validation"]}
        need([r["id"] for r in rows] == list(old), "validation list")
        for r in rows:
            need(all(r[k] == old[r["id"]][k] for k in ("frames", "components")), "scored nodes or times differ")
            need(math.isclose(r["ref_mm2"], old[r["id"]]["ref_mm2"], rel_tol=1e-12), "reference differs")
        out.update(recorded_pct=result["relative_pct"], recorded_mm=result["rmse_mm"],
                   worst_case_pp=max(abs(r["rel_pct"] - old[r["id"]]["rel_pct"]) for r in rows),
                   worst_case_mm=max(abs(r["rmse_mm"] - old[r["id"]]["rmse_mm"]) for r in rows))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    temp = a.out.with_suffix(".partial")
    temp.write_text(json.dumps(out, indent=1, allow_nan=False))
    temp.replace(a.out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("designs", "spec", "evaluate", "checkpoint")}), flush=True)
    return out


if __name__ == "__main__":
    main()
