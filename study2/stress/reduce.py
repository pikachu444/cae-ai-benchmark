"""Reduce the training and validation results of `solve.py` to the fields of study 1, in one file.

    python reduce.py RESULTS BUNDLE.tar

Study 1 stores one value per shell (fe/convert/to_zarr.py): the larger von Mises stress of the two
outermost integration points and the plastic strain of the middle one. Both studies use five points,
so the same values are layers 1 and 5, and layer 3, of the study 2 results. Test designs are never read.
"""

import argparse
import csv
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np

QUALITY = Path(__file__).resolve().parent / "quality.csv"
SPLITS = ("train", "val")
OUTER, MIDDLE = (0, 4), 2


def rounded(x, bits=15):
    """Zero the low mantissa bits (relative error < 2e-5) so that the array compresses."""
    raw = np.ascontiguousarray(x, "<f4").view("<u4")
    keep = 23 - bits
    return ((raw + np.uint32(1 << (keep - 1))) & ~np.uint32((1 << keep) - 1)).view("<f4")


def reduce(data):
    stress, strain = data["von_mises"], data["plastic_strain"]
    if stress.shape[-1] != 5 or strain.shape != stress.shape:
        raise ValueError("five integration points expected")
    return dict(
        time=data["time"],
        displacement=rounded(data["displacement"]),
        von_mises=np.maximum(stress[..., OUTER[0]], stress[..., OUTER[1]]),
        plastic_strain=strain[..., MIDDLE],
    )


def chosen(path=QUALITY):
    with path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in SPLITS]
    if any(r["failed"] for r in rows):
        raise ValueError("a design without a passed quality check")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    rows = chosen()
    with tarfile.open(args.bundle, "x") as tar:
        for row in rows:
            raw = (args.results / (row["key"] + ".npz")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["result"]:
                raise ValueError(row["key"] + " differs from quality.csv")
            with np.load(io.BytesIO(raw)) as data:
                out = io.BytesIO()
                np.savez_compressed(out, source=row["result"], deck=row["deck"], **reduce(data))
            info = tarfile.TarInfo(row["key"] + ".npz")
            info.size = out.tell()
            out.seek(0)
            tar.addfile(info, out)
    print(len(rows), "designs", args.bundle.stat().st_size, hashlib.sha256(args.bundle.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
