"""Run the review suite against the maintained package, ahead of archived study sources."""

from pathlib import Path
import sys

source = Path.home() / "projects/repos/hidenn-ai/src"
if not (source / "hidennbench/products/nonlinear.py").is_file():
    raise ImportError("install or check out the maintained HiDeNN implementation first")
sys.path.insert(0, str(source))
