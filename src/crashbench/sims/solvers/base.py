"""Subprocess boundaries; process success alone does not imply a QC pass."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from time import monotonic

import yaml


def setting(key: str, default: str = '') -> str:
    """Resolve environment overrides before local, untracked YAML."""
    value = os.getenv('CRASHBENCH_' + key.upper())
    if value:
        return value
    path = Path('configs/paths.yaml')
    options = yaml.safe_load(path.read_text(encoding='utf-8')) if path.is_file() else {}
    return str((options or {}).get(key) or default)


@dataclass(frozen=True)
class RunResult:
    """Exit status, discovered artifacts and legacy timing metadata."""
    returncode: int
    outputs: tuple[Path, ...]
    timing: dict


class SolverAdapter(ABC):
    """One adapter instance tracks the most recently prepared deck."""
    patterns: tuple[str, ...]
    deck: Path

    def prepare(self, deck: Path) -> Path:
        """Resolve the run directory and reject missing inputs before launch."""
        self.deck = Path(deck).resolve(strict=True)
        if not self.deck.is_file():
            raise ValueError('Expected a deck file')
        return self.deck

    def outputs(self) -> tuple[Path, ...]:
        """Discover native output files in the prepared job directory."""
        return tuple(sorted(path for pattern in self.patterns
                            for path in self.deck.parent.glob(pattern.format(stem=self.deck.stem))
                            if path.is_file()))

    @abstractmethod
    def run(self, deck: Path, threads: int = 1) -> RunResult:
        """Run the supplied input, without interpreting its physical results."""


class NativeCommand(SolverAdapter):
    """Single-process adapter for externally authored native input."""

    @abstractmethod
    def command(self, threads: int) -> list[str]:
        """Build argv for the prepared deck."""

    def run(self, deck: Path, threads: int = 1) -> RunResult:
        """Capture native stdout and stderr together in solver.log."""
        if threads < 1:
            raise ValueError('threads must be positive')
        work = self.prepare(deck).parent
        start = monotonic()
        with (work / 'solver.log').open('wb') as log:
            proc = subprocess.run(self.command(threads), cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
        return RunResult(proc.returncode, self.outputs(), {'total_s': monotonic() - start})
