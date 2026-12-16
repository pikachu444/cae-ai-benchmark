"""Tensor views of the run index, mesh, connectors and frame fields."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from torch import Tensor, device as TorchDevice

FIELDS = ("displacement", "von_mises", "plastic_strain")
# Fixed physical scales keep the input basis identical across transfer domains.
# Gauges are already spatial features. Never include solver outcomes or wall time.
PARAM_SCALES = {
    "velocity": 10, "mass": 100, "angle": 30, "offset": 50, "friction": 0.2,
    "barrier_distance": 10, "wall_friction": 0.2, "span": 400, "diameter": 60,
    "taper_ratio": 1, "groove_depth": 3, "groove_position": 30, "weld_pitch": 40,
    "pole_x": 45, "panel_gap": 20, "impact_x": 15, "module_gap": 0.3,
    "overlap": 1, "assembly_gap": 0.1,
}
PARAM_DIM = len(PARAM_SCALES)
MATERIALS = {"DP590": 1, "Al6061-T6": 2, "MAT_RIGID": 3}


@dataclass(frozen=True)
class Mesh:
    """Reference geometry and zero-based connectivity for one job."""
    coords: Tensor
    shells: Tensor
    part_id: Tensor
    thickness: Tensor
    node_part: Tensor
    material_id: Tensor
    pairs: Tensor
    parts: Tensor
    key: str
    tets: Tensor | None = None
    qoi: tuple[int, int] | None = None  # zero-based node row and displacement axis
    param_names: tuple[str, ...] = ()
    topology_key: str | None = None

    @property
    def elements(self) -> Tensor:
        """Return the active connectivity, including midside nodes for C3D10."""
        return self.shells if self.tets is None else self.tets

    def to(self, device: TorchDevice | str) -> Mesh:
        """Return a copy with tensors on the requested device."""
        return Mesh(**{k: v.to(device) if isinstance(v, Tensor) else v
                       for k, v in vars(self).items()})


@dataclass(frozen=True)
class Sample:
    """Physical targets at one time or a contiguous frame window."""
    mesh: Mesh
    params: Tensor
    time: Tensor
    targets: dict[str, Tensor]

    def to(self, device: TorchDevice | str) -> Sample:
        """Return a copy with tensors on the requested device."""
        return Sample(self.mesh.to(device), self.params.to(device), self.time.to(device),
                      {k: v.to(device) for k, v in self.targets.items()})


@dataclass(frozen=True)
class Run:
    """Identity and filesystem location of a single run."""
    example: str
    run_id: str
    path: Path

    @property
    def name(self) -> str:
        """Return the stable example/run identifier used for pairing."""
        return f"{self.example}/{self.run_id}"


