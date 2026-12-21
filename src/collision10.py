"""Phase 2. H3D trajectory only. Do not confuse a maximum envelope with a time series."""

from dynamic10 import Dynamic


class Collision(Dynamic):
    def __init__(self, root, spec, device):
        if spec["track"] != "p2_collision" or spec["ex"] not in ("01", "02"):
            raise ValueError("unexpected FE source")
        super().__init__(root, spec, device)
        if self.meta["fields"] != ["displacement"] or self.horizon != 120:
            raise ValueError("unexpected field contract")
        if self.lite:
            self.cfg["displacement_only"] = True
            self.cfg["loss"].update(von_mises=0.0, plastic_strain=0.0)
            assert self.norm.config is self.cfg
