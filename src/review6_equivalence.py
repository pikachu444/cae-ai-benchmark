"""§3.3 Eq. (7). Reproduce the frozen quads in the extended mixed-corner model with no updates."""

import torch
from context import V, record, rd, sha, rows, dump
from review6_data import ROOT
from armadillo.config import load, DEFAULT
from armadillo.objective import losses
from armadillo.fields import regular_frames
from review6_probe import Pair, OUTPUT


@torch.inference_mode()
def main():
    """Appendix A.1. Each validation case's five raw losses compared to the frozen preflight."""
    settings = load()
    destination = ROOT / "equivalence"
    if rd(OUTPUT / "run.json")["config"]["config_file"] != sha(DEFAULT):
        raise RuntimeError("settings changed")
    record(
        destination,
        dict(frozen=sha(OUTPUT / "run.json"), settings=sha(DEFAULT), torch=str(torch.__version__)),
    )
    report = {}
    for example in settings["audit"]["examples"]:
        pair = Pair(example, settings)
        frozen = rows(OUTPUT / example / "preflight.csv")
        differences = []
        for index, run in enumerate(pair.validation.runs):
            assert run.run_id == frozen[index]["case"]
            allowed = torch.where(regular_frames(pair.validation.times(index), settings))[0]
            sample = pair.validation.sample(index, int(allowed[len(allowed) // 2]))
            route = pair.route_for(sample.mesh)
            fields = pair.models["five"](sample, pair.stats, route)
            _, terms = losses(sample, fields, pair.stats, route)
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
