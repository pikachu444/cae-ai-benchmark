"""Rehearse a dependency split without writing to an active study or launching jobs."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def verify(original, phase2):
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise RuntimeError("evidence checks require assertions")
    with tempfile.TemporaryDirectory(prefix="cae-split-") as folder:
        work = Path(folder) / "Phase01/v2"
        # The local stop-flag test stamps HEAD. Read shared objects through a
        # disposable Git directory, keeping the study index and references isolated.
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--shared",
                "--single-branch",
                "--no-tags",
                "--no-checkout",
                str(ROOT),
                str(work),
            ],
            check=True,
        )
        for relative in ("src", "conf"):
            shutil.copytree(
                ROOT / relative,
                work / relative,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        shutil.copyfile(
            ROOT / "requirements-models.txt", work / "requirements-models.txt"
        )
        # Only the pre-existing evidence that the read-only checks consume.
        for relative in (
            "out/armadillo_data",
            "out/review9/prepared",
            "out/review9/cae-p1-search-rest-v9/verified.json",
            "out/review9/cae-p1-search-rest-v9/validation.csv",
            "out/review10/audit",
            "out/review10/ar",
            "out/review10/ar_masks",
            "out/review10/ar_start",
            "out/review10/roster.json",
            "out/review10/thermal/lift.csv",
            "out/review10/housing/lift.csv",
            *(
                "out/review10/cae-p1-expand-v10/" + item
                for item in (
                    "run.json",
                    "before.json",
                    "after.json",
                    "received",
                    "verified.json",
                    "validation.csv",
                )
            ),
            *(
                "out/review10/cae-main-bend-v10/" + item
                for item in ("status.jsonl", "reads.jsonl", "run.json", "before.json")
            ),
        ):
            link = work / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to((original / relative).resolve(strict=True))
        phone = Path(folder) / "Phase02/geometry_v2/out/neural10/phone/lift.csv"
        phone.parent.mkdir(parents=True)
        phone.symlink_to((phase2 / "out/neural10/phone/lift.csv").resolve(strict=True))
        env = os.environ.copy()
        env.pop("LOCAL_CONTROL7_PROOF", None)
        paths = [str(work / "src")]
        paths.extend(
            p
            for p in env.get("PYTHONPATH", "").split(os.pathsep)
            if p and Path(p).resolve() not in (ROOT / "src", original / "src")
        )
        env["PYTHONPATH"] = os.pathsep.join(paths)
        for args in [
            ["src/model_deps.py"],
            ["-m", "unittest", "discover", "-s", "src", "-p", "test_*.py", "-v"],
            ["src/evidence10.py", "--check-only"],
        ]:
            subprocess.run([sys.executable, "-B", *args], cwd=work, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "original", type=Path, help="private Phase01/v2 evidence directory"
    )
    parser.add_argument(
        "--phase2", type=Path, help="private Phase02/geometry_v2 directory"
    )
    options = parser.parse_args()
    study = options.original.resolve(strict=True)
    verify(study, options.phase2 or study.parents[1] / "Phase02/geometry_v2")
