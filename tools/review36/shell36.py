"""Study-1 shell trainer of review16 with predictions at every 0.5 ms output step."""

import torch
from dynamic10 import frame, move
from nemo8.reference import physical
from shell16 import Shell16


class Shell36(Shell16):
    @torch.inference_mode()
    def field_fine(self, rid, check):
        """Prediction and truth [T,N,3] in mm at 0.5, 1.0, ... ms, and the deformable-node mask."""
        if self.ar:
            raise ValueError("MeshGraphNet-AR advances 2 ms per step")
        self.model.eval()
        a = self.case(rid)
        truth = a.pop("targets")["displacement"][1:]
        a["targets"] = {}
        if not (self.lite or self.tc):
            return self.prediction(a, check).cpu(), truth, a["ar"]["body"]
        rows = []
        for j in range(1, len(a["time"])):
            check()
            if self.tc:
                value = physical(self.model(**self.inputs(a), frame=j), self.stats["position"])
                value = value - a["mesh"].coords.to(self.device)
            else:
                q = frame(a, j).to(self.device)
                value = self.norm.physical(self.model(q, self.norm, move(a["route"], self.device)), q.time)[
                    "displacement"
                ]
            rows.append(value.cpu())
        return torch.stack(rows), truth, a["ar"]["body"]
