"""Resolve model sources from Git-installed wheels without importing torch on the operator."""

from importlib.metadata import distribution
from importlib.util import find_spec
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def root(module):
    spec = find_spec(module)
    if spec is None or not spec.origin:
        raise ImportError(f"Install requirements-models.txt to use {module}")
    return Path(spec.origin).resolve().parent


def revisions():
    """Require an exact direct Git install and reject a shadowed checkout."""
    pins = (ROOT / "requirements-models.txt").read_text().splitlines()
    expected = {
        line.split()[0]: line.rsplit("@", 1)[1] for line in pins if " @ " in line
    }
    if set(expected) != {"hidenn-ai", "crashtral"}:
        raise ValueError("missing model pin")
    for package, module in (("hidenn-ai", "hidennbench"), ("crashtral", "crashtral")):
        dist = distribution(package)
        source = json.loads(dist.read_text("direct_url.json") or "{}")
        vcs = source.get("vcs_info", {})
        if (
            not re.fullmatch("[0-9a-f]{40}", expected[package])
            or vcs.get("vcs") != "git"
            or vcs.get("commit_id") != expected[package]
            or root(module) != Path(dist.locate_file(module)).resolve()
        ):
            raise RuntimeError(
                f"{package} does not resolve to the locked Git installation"
            )
    return expected


def crashtral_files():
    """Only include runtime code and configuration in private, offline payloads."""
    revisions()
    directory = root("crashtral")
    paths = [
        directory / name for name in ("__init__.py", "schema.py", "armadillo.json")
    ]
    paths.extend(sorted((directory / "armadillo").glob("*.py")))
    sources = {p.relative_to(directory.parent).as_posix(): p for p in paths}
    sources["crashtral_adapter.py"] = ROOT / "src/crashtral_adapter.py"
    return sources


def add_crashtral(archive):
    for name, path in crashtral_files().items():
        archive.write(path, "src/" + name)


if __name__ == "__main__":
    print(json.dumps(revisions(), sort_keys=True))
