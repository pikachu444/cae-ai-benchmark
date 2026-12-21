"""§3.3 Eqs. (7)–(9), Appendix E. Read-only integrity and paired validation audit."""

import json
import math
import sys
import numpy as np
import torch
from context import V, sha, rd, rows
from crashtral_adapter import Armadillo
from crashtral.armadillo.optim import make_optim

ROOT = V / "out/review6"
PAIRED = ROOT / "paired"


def verify(example, config, complete=False):
    """Table 6. Load both sets of model and optimizer state, verify paired draws and weight application."""
    folder = PAIRED / example
    saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
    assert saved["run"] == sha(PAIRED / "run.json")
    for arm in ["three", "five"]:
        model = Armadillo(config)
        model.load_state_dict(saved["models"][arm], strict=True)
        assert all(torch.isfinite(value).all() for value in model.parameters())
        for optimizer, state in zip(make_optim(model, config), saved["optimizers"][arm], strict=True):
            assert state["state"]
            optimizer.load_state_dict(state)
            for values in optimizer.state.values():
                for value in values.values():
                    if torch.is_tensor(value):
                        assert torch.isfinite(value).all()
    step = saved["step"]
    assert 0 < step <= config["audit"]["updates"]
    if complete:
        assert step == config["audit"]["updates"]
    with (folder / "paired.jsonl").open() as stream:
        for index in range(1, step + 1):
            row = json.loads(next(stream))
            assert row["step"] == index and row["three"]["lr"] == row["five"]["lr"]
            if index == 1:
                assert row["three"]["components"] == row["five"]["components"]
            for arm in ["three", "five"]:
                allowed = {
                    key: weight
                    for key, weight in config["loss"].items()
                    if arm == "five" or key not in config["audit"]["control_disable"]
                }
                expected = sum(row[arm]["components"][key] * weight for key, weight in allowed.items())
                assert math.isfinite(expected) and math.isfinite(row[arm]["preclip_norm"])
                assert math.isclose(row[arm]["loss"], expected, rel_tol=1.0e-10)
    print(example, "paired checkpoint", step, "weights, logs and optimizer states OK")
    if not complete:
        return
    # Predeclared endpoint. Each bootstrap unit is one complete validation trajectory.
    cases = rows(folder / f"val_{step}.csv")
    ids = rd(ROOT / "input" / (example + ".json"))["val"]
    assert len(cases) == 2 * len(ids)
    return endpoint(cases, ids, example)


def endpoint(cases, ids, example):
    """Appendix E. Pair complete validation trajectories, never individual frames or nodes."""
    assert len(cases) == 2 * len(ids) and len(set(ids)) == len(ids)
    summary = []
    scores = {
        arm: {entry["case"]: entry for entry in cases if entry["arm"] == arm}
        for arm in ("three", "five")
    }
    assert set(scores["three"]) == set(scores["five"]) == set(ids)
    for case in ids:
        assert int(scores["three"][case]["frames"]) == int(scores["five"][case]["frames"]) > 0
    for metric in ("relative_pct", "rmse_mm"):
        values = np.array(
            [[float(scores[arm][case][metric]) for case in ids] for arm in ("three", "five")]
        )
        assert np.isfinite(values).all()
        delta = values[1] - values[0]
        bootstrap = np.random.default_rng(41).choice(delta, (10000, len(ids))).mean(1)
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        three, five = values.mean(1)
        summary.append(
            dict(
                example=example,
                n=len(ids),
                metric=metric,
                three=float(three),
                five=float(five),
                delta=float(delta.mean()),
                lo=float(low),
                hi=float(high),
            )
        )
    print(summary)
    return summary


if __name__ == "__main__":
    configuration = rd(PAIRED / "run.json")["config"]["resolved"]
    final = "--final" in sys.argv
    if final and not (PAIRED / "complete.json").exists():
        raise SystemExit("paired diagnostic still running")
    for key in configuration["audit"]["examples"]:
        verify(key, configuration, final)
