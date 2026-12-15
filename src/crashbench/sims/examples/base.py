"""Parameter envelopes and deck-independent assembly construction."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..mesh import Model, ood_axes


@dataclass(frozen=True)
class ParamSpace:
    """Continuous ranges and axes eligible for ten-percent extrapolation."""
    code: str
    ranges: dict[str, tuple[float, float]]

    @property
    def ood(self) -> tuple[str, ...]:
        """Return ordered axes used by the OOD sampler."""
        return tuple(ood_axes(self.code, self.ranges))


class Example(ABC):
    """An impact assembly; None selects a sampled mass or speed."""
    name: str
    param_space: ParamSpace
    mass: float | None = None
    velocity: float | None = None
    end_time: float
    wall_friction: float | None = None

    @abstractmethod
    def build(self, params: dict) -> Model:
        """Build a validated mesh without emitting a deck."""

    def termination(self, params: dict) -> float:
        """Return requested end time in ms."""
        return self.end_time

    def metadata(self, model: Model) -> dict:
        """Resolve the impactor and control cards for a validated assembly."""
        return dict(mass=model.params['mass'] if self.mass is None else self.mass,
                    velocity=model.params['velocity'] if self.velocity is None else self.velocity,
                    end_time=self.termination(model.params), wall_friction=self.wall_friction)

    def generate(self, params: dict, out_dir: Path) -> Path:
        """Write a native keyword deck with its JSON sidecar."""
        model = self.build(params)
        return model.write(out_dir, **self.metadata(model))


EXAMPLES: dict[str, Example] = {}


def register_example(cls: type[Example]) -> type[Example]:
    """Register an example by unique plan code."""
    code = cls.param_space.code
    if code in EXAMPLES:
        raise ValueError(f'Duplicate example: {code}')
    EXAMPLES[code] = cls()
    return cls
