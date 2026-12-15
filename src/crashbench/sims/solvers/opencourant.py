"""Starter, Engine and byte-preserving converters for OpenCourant."""
import json
import math
import os
from pathlib import Path
import subprocess
from time import monotonic

import psutil

from .base import RunResult, SolverAdapter, setting


class OpenCourant(SolverAdapter):
    """Run the study distribution in a dedicated job directory."""
    patterns = ('*_0001.out', '*T01.csv', '*.vtk', '*_0001.rad')

    def __init__(self, root: Path | None = None, single_precision: bool = False) -> None:
        location = root or setting('opencourant_root')
        if not location:
            raise ValueError('Set CRASHBENCH_OPENCOURANT_ROOT or opencourant_root in configs/paths.yaml')
        self.root = Path(location).expanduser().resolve()
        self.platform = 'win64' if os.name == 'nt' else 'linux64'
        self.precision = '_sp' if single_precision else ''

    def executable(self, tool: str) -> Path:
        """Locate platform-suffixed binaries, or plain names on Unix."""
        suffix = self.precision if tool in ('starter', 'engine') else ''
        extension = '.exe' if os.name == 'nt' else ''
        binary = self.root / 'exec' / f'{tool}_{self.platform}{suffix}{extension}'
        if not binary.is_file() and os.name != 'nt':
            binary = self.root / 'exec' / (tool + suffix)
        return binary

    def validate_installation(self) -> None:
        """Check the toolchain before the batch replaces partial runs."""
        for tool in ('starter', 'engine', 'th_to_csv', 'anim_to_vtk'):
            path = self.executable(tool)
            if not path.is_file():
                raise FileNotFoundError(f'Missing solver executable: {path}')

    def run(self, deck: Path, threads: int = 1) -> RunResult:
        """Run stages in order, keeping diagnostic logs on every failure."""
        if threads < 1:
            raise ValueError('threads must be positive')
        deck = self.prepare(deck)
        work = deck.parent
        stem = deck.stem.removesuffix('_0000')
        minimum = float(os.getenv('CRASH_MIN_FREE_GB', '1'))
        if not math.isfinite(minimum) or minimum <= 0:
            raise ValueError('Invalid RAM threshold')
        if psutil.virtual_memory().available <= minimum * 1024**3:
            return RunResult(1, (), {'blocked': 'RAM check blocked launch'})
        lib = self.root / 'extlib'
        paths = [lib / name / self.platform for name in ('hm_reader', 'h3d/lib', 'intelOneAPI_runtime')]
        env = dict(os.environ, RAD_CFG_PATH=str(self.root / 'hm_cfg_files'), RAD_H3D_PATH=str(paths[1]),
                   OMP_NUM_THREADS=str(threads), KMP_STACKSIZE='400m', TEMP=str(work), TMP=str(work),
                   TMPDIR=str(work), PATH=os.pathsep.join([*map(str, paths), os.environ.get('PATH', '')]))
        if os.name != 'nt':
            env['LD_LIBRARY_PATH'] = os.pathsep.join([*map(str, paths), env.get('LD_LIBRARY_PATH', '')])

        def invoke(tool: str, *args: str, output: Path | None = None) -> None:
            with (work / f'{tool}.log').open('ab') as log:
                command = [str(self.executable(tool)), *args]
                if output is None:
                    subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                else:
                    with output.open('wb') as stream:
                        subprocess.run(command, cwd=work, env=env, stdout=stream, stderr=log, check=True)
                    if not output.stat().st_size:
                        raise ValueError(f'Empty conversion: {output.name}')

        if self.outputs() or (work / (stem + 'T01')).exists() or any(work.glob(f'{stem}*A[0-9][0-9][0-9]')):
            raise ValueError('Use a clean run directory; native output already exists')
        start = monotonic()
        timing = {'version': setting('opencourant_version', 'unknown')}
        status = 0
        try:
            invoke('starter', '-i', deck.name, '-np', '1', '-nt', str(threads))
            started = monotonic()
            timing['starter_s'] = round(started - start, 1)
            engines = list(work.glob(f'{stem}*_0001.rad'))
            if len(engines) != 1:
                raise ValueError('Expected exactly one Engine deck; see starter.log')
            invoke('engine', '-i', engines[0].name, '-nt', str(threads))
            finished = monotonic()
            timing['engine_s'] = round(finished - started, 1)
            history = work / (stem + 'T01')
            if history.is_file():
                invoke('th_to_csv', history.name)
                if not (work / (history.name + '.csv')).is_file():
                    raise ValueError('Missing history CSV; see th_to_csv.log')
            animations = sorted(work.glob(f'{stem}*A[0-9][0-9][0-9]'))
            for frame in animations:
                invoke('anim_to_vtk', frame.name, output=frame.with_suffix('.vtk'))
            timing.update(vtk_s=round(monotonic() - finished, 1), anim_files=len(animations),
                          vtk_files=len(list(work.glob('*.vtk'))))
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            status = getattr(exc, 'returncode', 1)
            timing['error'] = str(exc)
        timing['total_s'] = round(monotonic() - start, 1)
        (work / 'timing.json').write_text(json.dumps(timing) + '\n', encoding='utf-8')
        return RunResult(status, self.outputs(), timing)
