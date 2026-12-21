"""Same FP32 loss, optimizer, augmentation and canonical routing as review 7."""

import random, torch
from crashbench.data.schema import Mesh, Sample
from crashtral.armadillo.adapter import prepare, deformable_route
from crashtral.armadillo.config import load
from crashtral.armadillo.fields import Norm, augment
from crashtral_adapter import Armadillo
from crashtral.armadillo.optim import make_optim
from crashtral.armadillo.trial import step_batch


def create(name, example, root, device):
    torch.manual_seed(41)
    rng = random.Random(41)
    settings = load(name)
    saved = torch.load(root / (example + ".pt"), map_location="cpu", weights_only=True)
    mesh = Mesh(**saved["mesh"])
    sample = Sample(mesh, saved["params"], saved["time"], saved["targets"])
    route = deformable_route(mesh, prepare(mesh, settings), settings)
    route = {key: value.to(device) for key, value in route.items()}
    network = Armadillo(settings).to(device)
    opt = make_optim(network, settings)
    norm = Norm(**saved["norm"], config=settings).to(device)

    def update(step):
        aug, rotation = augment(sample, rng, example, settings)
        result = step_batch(
            network,
            opt,
            [(aug.to(device), route, rotation.to(device))],
            norm,
            settings["loss"],
            step,
            1600,
        )
        return result["loss"]

    return update
