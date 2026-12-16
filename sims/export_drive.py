"""Write per-example uncompressed tars of verified Zarr stores to a folder.

    python sims/export_drive.py <out_dir> [--examples E01 E05 ...] [--done DONE_partial] [--commit HASH]

Only stores with a .verified marker under data/<example>/ are included (never data/_superseded).
Each tar is written as <name>.tar.partial and renamed when complete. index.csv is copied the same way.
"""
import argparse
import csv
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def write_tar(example_dir, out, included):
    stores = sorted(p.parent for p in example_dir.glob("*.zarr/.verified"))
    included.update(s.name[:-5] for s in stores)
    tmp = out / f"{example_dir.name[:3]}.tar.partial"
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for store in stores:
            tar.add(store, arcname=f"{example_dir.name}/{store.name}")
    tmp.replace(out / f"{example_dir.name[:3]}.tar")
    return len(stores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--examples", nargs="+")
    ap.add_argument("--done", default="DONE_partial")
    ap.add_argument("--commit", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted(d for d in DATA.iterdir() if d.is_dir() and d.name[:1] == "E" and d.name[1:3].isdigit())
    if args.examples:
        order = {e: i for i, e in enumerate(args.examples)}
        dirs = sorted((d for d in dirs if d.name[:3] in order), key=lambda d: order[d.name[:3]])
    counts, included = {}, set()
    for d in dirs:
        counts[d.name] = write_tar(d, out, included)
        print(d.name, counts[d.name], flush=True)
    # Only index runs that are inside the tars (the batch may verify more meanwhile).
    with (DATA / "index.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, [r for r in reader if r["run_id"] in included]
    tmp = out / "index.csv.partial"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "index.csv")
    splits = Counter((r["example"], r["split"]) for r in rows)
    lines = [f"date: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
             f"crashbench_commit: {args.commit}", f"total_runs_in_tars: {sum(counts.values())}",
             f"index_rows: {len(rows)}", "per_example (tar runs; index splits):"]
    for name, n in counts.items():
        s = {k: splits[(name, k)] for k in ("train", "val", "test", "ood", "contact_study") if splits[(name, k)]}
        lines.append(f"  {name}: {n}; {s}")
    (out / args.done).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
