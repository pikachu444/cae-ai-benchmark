"""Appendix A.1. Exercise the complete time integration of the metric on one validation case per example.
Smoke test for checkpoint inference, with no comparisons or feedback to training.
"""

import torch
from context import V, record, sha, rd, dump
from crashtral.armadillo.trial import validate
from crashtral.armadillo.adapter import deformable_route
from crashtral_adapter import Armadillo
from crashtral.armadillo.fields import regular_frames
from review6_data import ROOT, restore, route_path


def main():
    """Appendix E. Test the route from both checkpoint states to one full time-series metric per arm."""
    destination = ROOT / "clockcheck"
    source = ROOT / "paired"
    settings = rd(source / "run.json")["config"]["resolved"]
    record(
        destination,
        dict(run=sha(source / "run.json"), scope="val:first/clockcount", torch=str(torch.__version__)),
    )
    checks = []
    for example in settings["audit"]["examples"]:
        _, validation, norm = restore(example, settings)
        validation.runs = validation.runs[:1]
        stored = torch.load(source / example / "last.pt", weights_only=True, map_location="cpu")
        assert stored["run"] == sha(source / "run.json")
        models = {}
        for key in ("three", "five"):
            model = Armadillo(settings)
            model.load_state_dict(stored["models"][key], strict=True)
            models[key] = model
        raw = validation.sample(0, 1).mesh
        cache = deformable_route(raw, torch.load(route_path(raw), weights_only=True), settings)
        results = validate(models, validation, norm, lambda mesh: cache)
        expected = int(regular_frames(validation.times(0), settings).sum())
        assert len(results) == 2 and all(row["frames"] == expected for row in results)
        checks.append(dict(example=example, step=stored["step"], frames=expected, arms=len(results)))
    print(checks)
    dump(destination / "finite.json", checks)


if __name__ == "__main__":
    main()
