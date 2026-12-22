"""R19: absolute time at every AR transition. FIG missing-input control is pilot-only."""

import torch
from ar9 import pair
from dynamic10 import Dynamic, move
from nemo8.reference import future_label
from shared16 import Recurrent, vector_names
from shell16 import Shell16


def conditioned(state, j, horizon):
    """For t=0,2,... ms predict t+2 ms. Use Geo's nominal 0.5 ms frame labels.

    Normalize against the common model horizon, never the observed case length.
    Preserve the entire [P] vector, append one scalar, broadcast inside Recurrent.
    """
    design = state["design"]
    if design.ndim != 1 or j < 0 or not isinstance(j, int):
        raise ValueError("expected base vector and zero-based transition")
    clock = design.new_tensor([future_label(4 * (j + 1), horizon)])
    return dict(state, design=torch.cat((design, clock)))


def reset_schedule(trial):
    trial.schedules = [
        torch.optim.lr_scheduler.CosineAnnealingLR(o, trial.total, eta_min=3e-7)
        for o in trial.opts
    ]


class TimedShell(Shell16):
    def __init__(self, root, spec, device, geometry):
        super().__init__(root, spec, device, geometry)
        assert self.ar
        torch.manual_seed(spec["seed"])
        self.model = Recurrent(len(vector_names(self.ex)) + 1).to(device)
        self.opts = [
            torch.optim.Adam(
                self.model.parameters(),
                lr=self.lr,
                fused=str(device).startswith("cuda"),
            )
        ]
        reset_schedule(self)

    def update(self, step):
        self.model.train()
        idx = (step - 1) % len(self.pool)
        if idx == 0:
            self.order.shuffle(self.pool)
        rid, j = self.pool[idx]
        a = self.case(rid)
        self.samples += 1
        self.supervised += 1
        (opt,) = self.opts
        opt.zero_grad(set_to_none=True)
        transition = pair(a["ar"], a["targets"]["displacement"], j)
        r = conditioned(transition, j, self.horizon)
        objective = self.model.training_objective(move(r, self.device), self.cal)
        objective.backward()
        opt.step()
        self.schedules[0].step()
        return float(objective.detach())

    @torch.inference_mode()
    def prediction(self, a, check):
        self.model.eval()
        length = len(a["time"]) - 1
        if not 4 <= length <= self.horizon:
            raise ValueError("time outside model support")
        g = move(a["ar"], self.device)
        state = dict(g, previous=g["before"], current=g["reference"])
        seq = []
        moving = g["moving"]
        for j in range(length // 4):
            check()
            nxt, _ = self.model.advance(conditioned(state, j, self.horizon), self.cal)
            displacement = nxt - g["reference"]
            displacement[moving, 2] = displacement[moving, 2].mean()
            state.update(
                previous=state["current"], current=g["reference"] + displacement
            )
            seq.append(displacement * g["scale"])
        return torch.stack(seq)


class FigControl(Shell16):
    """v9 CrashReference path. Only xyz + thickness, train bounds and corrected axes."""

    inputs = Dynamic.inputs

    def __init__(self, root, spec, device, geometry):
        from nemo8.models import CrashReference, optimizers

        assert (spec["role"], spec["updates"], spec["model"], spec["rate"]) == (
            "pilot",
            800,
            "figconvunet",
            0.0064,
        )
        assert spec["ex"] in ("E03", "E07", "E10")
        super().__init__(root, spec, device, geometry)
        torch.manual_seed(spec["seed"])
        self.model = CrashReference(
            self.name, self.horizon, bounds=self.meta["bounds"], upstream_axis=False
        ).to(device)
        self.opts = optimizers(self.model, self.lr)
        reset_schedule(self)


def factory(original):
    def materialize(root, spec, device, plan):
        if spec.get("control") == "fig_without_design":
            return FigControl(root, spec, device, plan["geometry"])
        if spec["model"] == "meshgraphnet_ar":
            assert spec["track"] in ("p1_dynamic", "p2_collision")
            return TimedShell(root, spec, device, plan["geometry"])
        return original(root, spec, device, plan)

    return materialize


if __name__ == "__main__":
    import worker16, runner16

    runner16.materialize = factory(runner16.materialize)
    worker16.run()
