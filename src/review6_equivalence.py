"""§3.3 Eq. (7). Reproduce the frozen quads in the extended mixed-corner model with no updates."""

import torch
from context import V, record, rd, sha, rows, dump
from review6_data import ROOT
from crashtral.armadillo.config import load, DEFAULT
from crashtral.armadillo.objective import losses
from crashtral.armadillo.fields import regular_frames
from review6_data import restore, route_path
from crashtral_adapter import Armadillo

OUTPUT = ROOT / "paired"


@torch.no_grad()
def main():
    """Appendix A.1. Each validation case's five raw losses compared to the frozen preflight."""
    settings = load()
    destination = ROOT / "shell_parity"
    if rd(OUTPUT / "run.json")["config"]["config_file"] != sha(DEFAULT):
        raise RuntimeError("settings changed")
    record(
        destination,
        dict(frozen=sha(OUTPUT / "run.json"), settings=sha(DEFAULT), torch=str(torch.__version__)),
    )
    report = {}
    for example in settings["audit"]["examples"]:
        _, validation, stats = restore(example, settings)
        torch.manual_seed(settings["audit"]["seed"])
        model = Armadillo(settings)
        frozen = rows(OUTPUT / example / "preflight.csv")
        differences = []
        for index, run in enumerate(validation.runs):
            assert run.run_id == frozen[index]["case"]
            allowed = torch.where(regular_frames(validation.times(index), settings))[0]
            sample = validation.sample(index, int(allowed[len(allowed) // 2]))
            route = torch.load(route_path(sample.mesh), weights_only=True)
            fields = model(sample, stats, route)
            _, terms = losses(sample, fields, stats, route)
            differences.extend(
                abs(float(value) - float(frozen[index][key])) for key, value in terms.items()
            )
        report[example] = dict(cases=len(frozen), values=len(differences), max_abs=max(differences))
        if max(differences) > 1.0e-6:
            raise ValueError(report)
    dump(destination / "out.json", report)
    print(report)


if __name__ == "__main__":
    main()
