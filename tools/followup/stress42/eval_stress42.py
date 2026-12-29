"""Validation errors of displacement, von Mises stress and plastic strain of a finished model.

    python eval_stress42.py --application application.json --checkpoint checkpoint.pt --out errors.json

Takes a checkpoint of train_stress42.py, or a finished 24,000-update Crashtral checkpoint, which already
predicts both fields although its result.json holds displacement only.
"""

import argparse
import json
from pathlib import Path

import stress42 as s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--application", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=s.CASES)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args(argv)
    app, _ = s.application(a.application)
    cp = s.read_checkpoint(a.checkpoint)
    spec = cp["spec"]
    if app["jobs"].get(spec["id"], spec) != spec:
        raise SystemExit("checkpoint and application differ")
    s.compatible(cp, spec)
    if spec["model"] not in s.LITE and "run" not in cp:
        raise SystemExit("this model was trained on displacement only")
    t = s.build(app, spec, a.cases, a.device)
    if t.lite:
        s.fit_fields(t)  # only for the additional bounded scores
    else:
        run = cp["run"]
        s.fit_fields(t, run["eps_scale"])
        s.setup_run(t, run["mode"], run["updates"], run["rate"], run["head"])
    t.model.load_state_dict(cp["state"], strict=True)
    cases = s.evaluate(t)
    result = dict(spec=spec, mean=s.summary(cases), validation=cases)
    a.out.write_text(json.dumps(result, indent=1, allow_nan=False))
    for r in cases:
        print(json.dumps(r))
    print(json.dumps(result["mean"]))
    return result


if __name__ == "__main__":
    main()
