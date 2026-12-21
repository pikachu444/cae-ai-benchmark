"""Compare installed models against the pre-split commit on an identical synthetic input."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from crashbench.data.schema import PARAM_DIM
from crashtral.armadillo.config import load
from crashtral.armadillo.objective import losses
from crashtral_adapter import Armadillo

BASE = "2f800bc07b39c3ad4a6424692225a6a0e5752fc6"
REPO = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def compare(folder):
    paths = (
        git(
            "ls-tree",
            "-r",
            "--name-only",
            BASE,
            "src/armadillo",
            "conf/armadillo.json",
            "src/test_armadillo.py",
        )
        .decode()
        .splitlines()
    )
    for relative in paths:
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git("show", BASE + ":" + relative))
    sys.path.insert(0, str(folder / "src"))
    from test_armadillo import synthetic
    from armadillo.config import load as legacy_settings
    from armadillo.model import Armadillo as Legacy
    from armadillo.objective import losses as legacy_losses

    for name in ("lite-5M", "lite-29M", "paper-S", "paper-M"):
        assert load(name) == legacy_settings(name)
    for name in ("lite-5M", "lite-29M"):
        torch.manual_seed(41)
        # Use several patches on the small fixture, keeping every other setting.
        config = dict(load(name), patch_size=3)
        sample, stats, route = synthetic(config)
        sample = replace(
            sample, params=torch.arange(PARAM_DIM, dtype=torch.float32) * 0.2
        )
        before, after = Legacy(config).eval(), Armadillo(config).eval()
        after.load_state_dict(before.state_dict(), strict=True)
        with torch.no_grad():
            reference = before(sample, stats, route)
            actual = after(sample, stats, route)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            old = legacy_losses(sample, reference, stats, route)
            new = losses(sample, actual, stats, route)
            torch.testing.assert_close(new, old, rtol=0, atol=0)
            print(
                name,
                len(actual),
                "outputs and",
                len(new[1]),
                "loss terms match exactly",
            )


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        compare(Path(directory))
