"""Train-only, FP32 measurement. Direct models take one full trajectory, Geo TC one future query."""

import torch
from nemo8.models import CrashReference, optimizers
from nemo8.reference import loss


def create(name, example, root, device):
    torch.manual_seed(41)
    item = torch.load(root / (example + "_ref.pt"), weights_only=True, map_location="cpu")
    future = item.pop("future").to(device)
    item.pop("stats")
    data = {key: value.to(device) for key, value in item.items()}
    horizon = future.shape[1]
    model = CrashReference(name, horizon).to(device).train()
    opts = optimizers(model)

    def update(step):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        if name == "geotransolver":
            j = (step - 1) % horizon
            est = model(data["x"], frame=j + 1)
            objective = loss(est, future[:, j])
        else:
            objective = loss(model(**data), future)
        objective.backward()
        for opt in opts:
            opt.step()
        return float(objective.detach())

    return update
