"""CPU check. 1) model02.make with the 40-design settings and the finished weights gives the published
score of one validation design. 2) Two updates and one scoring run on the 52-design pack work."""

import json
import sys
from pathlib import Path

import torch
from local16 import data

from context import V, rd, sha
import runner16
from model02 import condition, make

HERE = Path(__file__).resolve().parent
torch.set_num_threads(2)
plan = rd(HERE / "plan.json")
print({rd(HERE / f"application-{m}.json")["commit"] for m in plan["applications"]})
for key, job in plan["jobs"].items():
    spec = job["spec"]
    if sys.argv[1:] and spec["model"] not in sys.argv[1:]:
        continue
    file = HERE / f"application-{job['application']}.json"
    assert sha(file) == plan["applications"][job["application"]]
    app = rd(file)
    trial = make(app, spec, data("E02"), "cpu")
    work = V / "out/review21" / spec["id"]
    result = rd(work / "result.json")
    trial.model.load_state_dict(torch.load(work / "checkpoint.pt", map_location="cpu", weights_only=False)["state"])
    trial.meta["val"] = trial.meta["val"][:1]
    got = runner16.evaluate(trial, lambda: None, "x")[0]
    want = next(r for r in result["validation"] if r["id"] == got["id"])
    print(key, got["id"], "40 designs: here", got["rel_pct"], "published", want["rel_pct"], flush=True)
    assert abs(got["rel_pct"] - want["rel_pct"]) < 0.02
    if "lazy20" in sys.modules:  # allowed once per process, the notebook has one model per process
        sys.modules["lazy20"].setup = lambda: None
    app = rd(file)
    condition(plan, app, spec["model"], HERE.parent / "pack52/cases", sha)
    trial = make(app, spec, HERE.parent / "pack52/cases", "cpu")
    assert trial.total == 8000 and trial.samples == 0 and len(trial.meta["train"]) == 52
    losses = [trial.update(i) for i in (1, 2)]
    trial.meta["val"] = trial.meta["val"][:1]
    print("   52 designs:", losses, runner16.evaluate(trial, lambda: None, "x")[0]["rel_pct"], flush=True)
