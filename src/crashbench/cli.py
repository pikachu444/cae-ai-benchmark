"""Crashbench command line. Import expensive backends only when selected."""
import argparse
import json
from pathlib import Path
import sys

import yaml

from .logging import configure_logging


def simulation(argv: list[str]) -> int:
    """Dispatch single-job commands and the restartable batch scheduler."""
    from .sims.registry import EXAMPLES

    if argv[:1] == ['batch']:
        from .sims.batch import main as batch
        return batch(argv[1:])
    parser = argparse.ArgumentParser(prog='crashbench sim')
    commands = parser.add_subparsers(dest='action', required=True)
    generate = commands.add_parser('generate', help='Write a keyword deck and metadata')
    generate.add_argument('example', nargs='?', choices=EXAMPLES)
    generate.add_argument('--config', type=Path)
    generate.add_argument('--params', type=json.loads, default={})
    generate.add_argument('--out', type=Path, required=True)
    run = commands.add_parser('run', help='Launch one native input')
    run.add_argument('deck', type=Path)
    run.add_argument('--solver', choices=['opencourant', 'lsdyna', 'abaqus'], default='opencourant')
    run.add_argument('--threads', type=int, default=1)
    run.add_argument('--sp', action='store_true')
    commands.add_parser('batch', help='Schedule a CSV plan')
    commands.add_parser('qc', help='Check native output').add_argument('directory', type=Path)
    convert = commands.add_parser('convert', help='Convert and verify native output')
    convert.add_argument('directory', type=Path)
    convert.add_argument('store', type=Path)
    convert.add_argument('--verify-only', action='store_true')
    convert.add_argument('--split', default='')
    args = parser.parse_args(argv)
    if args.action == 'generate':
        profile = yaml.safe_load(args.config.read_text(encoding='utf-8')) if args.config else {}
        code = args.example or profile.get('example')
        if code not in EXAMPLES or not isinstance(args.params, dict):
            parser.error('Provide a known example and a JSON object of parameters')
        params = {**profile.get('params', {}), **args.params}
        print(EXAMPLES[code].generate(params, args.out))
    elif args.action == 'run':
        from .sims.solvers.abaqus import Abaqus
        from .sims.solvers.lsdyna import LSDyna
        from .sims.solvers.opencourant import OpenCourant

        adapter = {'opencourant': lambda: OpenCourant(single_precision=args.sp),
                   'lsdyna': LSDyna, 'abaqus': Abaqus}[args.solver]()
        result = adapter.run(args.deck, args.threads)
        print(json.dumps({'outputs': list(map(str, result.outputs)), **result.timing}))
        return result.returncode
    elif args.action == 'qc':
        from .sims.qc import check

        result = check(args.directory)
        print(json.dumps(result.as_dict()))
        return int(not result.passed)
    elif args.action == 'convert':
        from .data.zarr_io import convert, verify

        if not args.verify_only:
            diagnostics = None
            if any(args.directory.glob('*_0001.out')):
                from .sims.pilot import check_output

                deck, = args.directory.glob('*.k')
                metadata = json.loads(deck.with_suffix('.json').read_text(encoding='utf-8'))
                diagnostics = check_output(deck, metadata)
            convert(args.directory, args.store, split=args.split, qc=diagnostics)
        print(json.dumps(verify(args.directory, args.store)))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one benchmark command and return a shell exit code."""
    configure_logging()
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog='crashbench', description=__doc__)
    parser.add_argument('command', choices=['sim', 'data', 'train', 'sweep', 'estimate', 'bench', 'eval', 'plot'])
    command = parser.parse_args(argv[:1]).command
    if command == 'sim':
        return simulation(argv[1:])
    if command == 'data':
        from .data.unpack import main as dispatch
    elif command == 'estimate':
        from .train.estimate import main as dispatch
    elif command == 'bench':
        from .train.bench import main as dispatch
    elif command == 'train':
        from .train.trainer import main as dispatch
    elif command == 'sweep':
        from .train.sweep import main as dispatch
    elif command == 'eval':
        from .eval.evaluate import main as dispatch
    else:
        from .viz.plots import main as dispatch
    dispatch(argv[1:])
    return 0
