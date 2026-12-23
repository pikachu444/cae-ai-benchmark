"""MGN-AR normalisation statistics that include the training noise, as DeepMind's code computes them.

DeepMind adds noise in dataset.py (add_noise) before cloth_model.py feeds the online normalisers, so
velocity, edge and acceleration statistics all contain it. pack9, pack10 and packcollision10 measured
noise-free states. Usage, on training packs only:

    python tools/scale_audit/recalibrate.py <pack folder> <example> <new meta file>
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools/review16")]

import torch
from ar9 import pair
from nemo8.autoregressive import noisy_pair, operators, targets
from nemo8.reference import preset

SEED = 0


class Moments:
    def __init__(self):
        self.count, self.total, self.square = 0, 0.0, 0.0

    def add(self, x):
        x = x.double()
        self.count += len(x)
        self.total = self.total + x.sum(0)
        self.square = self.square + x.square().sum(0)

    def get(self):
        mean = self.total / self.count
        var = (self.square / self.count - mean.square()).clamp_min(0)
        return mean.float(), (var + 1e-8).sqrt().float()


def calibrate(cases, recipe=None, seed=SEED):
    """cases yields (graph, displacement, number of 2 ms steps) for training designs."""
    recipe = recipe or preset("meshgraphnet_ar")
    generator = torch.Generator().manual_seed(seed)
    sums = {k: Moments() for k in ("mesh", "world", "velocity", "output")}
    for g, u, steps in cases:
        for j in range(steps):
            r = pair(g, u, j)
            noise = torch.randn(r["current"].shape, generator=generator) * recipe["sigma"]
            current, future = noisy_pair(r["current"], r["future"], r["free"], recipe, noise)
            _, mesh, world = operators(
                g["reference"], current, g["structural"], recipe["radius"]
            )
            sums["mesh"].add(mesh)
            sums["world"].add(world)
            sums["velocity"].add(current - r["previous"])
            sums["output"].add(targets(r["previous"], current, future)[g["normal"]])
    return {k: v.get() for k, v in sums.items()}


def main(root, example, target):
    if Path(target).exists():
        raise FileExistsError(target)
    from dynamic10 import load_case

    root = Path(root)
    meta = torch.load(root / (example + ".pt"), map_location="cpu", weights_only=True)
    lengths = meta.get("lengths", {})

    def cases():
        for rid in meta["train"]:
            a = load_case(root, rid)
            yield a["ar"], a["targets"]["displacement"], lengths.get(rid, meta["horizon"]) // 4

    new = calibrate(cases())
    for name in ("velocity", "output"):
        print(name, "std", meta["calibration"][name][1].tolist(), "->", new[name][1].tolist())
    torch.save(dict(meta, calibration=new, calibration_noise=dict(seed=SEED)), target)


if __name__ == "__main__":
    main(*sys.argv[1:])
