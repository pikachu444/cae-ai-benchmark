"""Publish one finished example to the shared Drive folder.

    python sims/publish_example.py <out_dir> E01 --commit HASH [--final]

Writes <out_dir>/E01.tar (verified stores only, via .partial + rename), keeps
<out_dir>/manifest.json (example -> run_ids in its tar), rewrites index.csv with
exactly the runs present in the tars, and writes DONE_E01 with split counts.
--final also writes the overall DONE.
"""
import argparse
import csv
import json
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SPLITS = ("train", "val", "test", "ood", "contact_study")


def tar_runs(path):
    with tarfile.open(path) as tar:
        return sorted({n.split("/")[1][:-5] for n in tar.getnames()
                       if n.count("/") >= 1 and n.split("/")[1].endswith(".zarr")})


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("example")
    ap.add_argument("--commit", default="")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    out, code = Path(args.out), args.example
    folder = next(d for d in DATA.iterdir() if d.is_dir() and d.name.startswith(code + "_"))

    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {p.stem: tar_runs(p) for p in sorted(out.glob("E??.tar"))}

    stores = sorted(p.parent for p in folder.glob("*.zarr/.verified"))
    tmp = out / f"{code}.tar.partial"
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for store in stores:
            tar.add(store, arcname=f"{folder.name}/{store.name}")
    tmp.replace(out / f"{code}.tar")
    manifest[code] = [s.name[:-5] for s in stores]
    write_atomic(manifest_path, json.dumps(manifest, indent=1) + "\n")

    present = {r for ids in manifest.values() for r in ids}
    with (DATA / "index.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, [r for r in reader if r["run_id"] in present]
    tmp = out / "index.csv.partial"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "index.csv")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    counts = Counter(r["split"] for r in rows if r["run_id"][:3] == code)
    lines = [f"example: {folder.name}", f"date: {now}", f"crashbench_commit: {args.commit}",
             f"runs_in_tar: {len(stores)}", "splits: " + json.dumps({k: counts[k] for k in SPLITS if counts[k]})]
    write_atomic(out / f"DONE_{code}", "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    if args.final:
        per = Counter((r["run_id"][:3], r["split"]) for r in rows)
        body = [f"date: {now}", f"crashbench_commit: {args.commit}", f"total_runs: {len(rows)}"]
        for ex in sorted(manifest):
            body.append(f"  {ex}: {len(manifest[ex])} " + json.dumps({k: per[(ex, k)] for k in SPLITS if per[(ex, k)]}))
        write_atomic(out / "DONE", "\n".join(body) + "\n")
        print("\n".join(body), flush=True)


if __name__ == "__main__":
    main()
