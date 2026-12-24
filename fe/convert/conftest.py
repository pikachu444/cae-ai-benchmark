import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE.parent / "study1", HERE):
    sys.path.insert(0, str(folder))
