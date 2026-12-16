"""Stage the verified per-example archives from a Kaggle dataset on local disk."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory


def _relative(name: str) -> Path:
    path = Path(name)
    # Reject parent components and Windows path aliases even on a Linux host.
    if (path.anchor or ".." in path.parts or "\\" in name or ":" in name
            or any(p.endswith((".", " ")) for p in path.parts)):
        raise ValueError(f"unsafe dataset path: {name!r}")
    return path


def _stores(index: Path) -> set[Path]:
    stores = set()
    with index.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row.get("path") or row.get("zarr_path") or f"{row['example']}/{row['run_id']}.zarr"
            store = _relative(name)
            if store.suffix != ".zarr" or store in stores:
                raise ValueError(f"invalid or duplicate indexed store: {name!r}")
            stores.add(store)
    if not stores:
        raise ValueError(f"no stores in {index}")
    return stores


def _extract(archive: Path, stage: Path, stores: set[Path], pending: set[Path]) -> set[Path]:
    """Copy regular files only. A marker can precede the actual data in the tar."""
    found = set()
    with tarfile.open(archive, "r|*", bufsize=1024 * 1024) as tar:
        for member in tar:
            relative = _relative(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"unsupported archive member: {member.name}")
            store = next((p for p in relative.parents if p.suffix == ".zarr"), None)
            if store not in stores:
                raise ValueError(f"unindexed archive member: {member.name}")
            if store not in pending:
                continue
            found.add(store)
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    for store in found:
        if not (stage / store / ".verified").is_file():
            raise ValueError(f"missing .verified marker for {store} in {archive}")
    return found


def unpack(src: Path, dst: Path) -> tuple[int, int]:
    """Return counts of newly extracted and already verified stores."""
    index = src / "index.csv"
    stores = _stores(index)
    dst = dst.resolve()
    dst.mkdir(parents=True, exist_ok=True)
    published = dst / "index.csv"
    if published.is_symlink() or (published.exists() and published.read_bytes() != index.read_bytes()):
        raise FileExistsError(f"conflicting index at {published}, use a fresh destination")

    pending = set()
    for store in stores:
        target = dst / store
        marker = target / ".verified"
        if target.resolve() != target or marker.is_symlink():
            raise ValueError(f"redirected destination: {target}")
        if target.exists() and not marker.is_file():
            raise FileExistsError(f"existing store missing .verified marker: {target}")
        if not marker.is_file():
            pending.add(store)

    count = len(pending)
    with TemporaryDirectory(dir=dst, prefix=".unpack-") as tmp:
        stage = Path(tmp)
        for archive in sorted(src.iterdir()):
            if not pending:
                break
            if archive.suffix.lower() not in {".cbtar", ".tar"}:
                continue
            # The publisher names archives E01.tar, E02.tar, etc. Avoid even
            # reading completed multi-GB archives when restarting a session.
            matching = {s for s in stores if archive.stem in (s.parent.name, s.parent.name.split("_")[0])}
            if matching and matching.isdisjoint(pending):
                continue
            found = _extract(archive, stage, stores, pending)
            for store in found:
                (dst / store).parent.mkdir(parents=True, exist_ok=True)
                (stage / store).rename(dst / store)
            pending.difference_update(found)
        if pending:
            raise ValueError(f"{len(pending)} indexed stores missing from archives, including {min(pending)}")
        if not published.exists():
            shutil.copyfile(index, stage / "index.csv")
            (stage / "index.csv").rename(published)
    return count, len(stores) - count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="crashbench data", description=__doc__)
    parser.add_argument("action", choices=["unpack"])
    parser.add_argument("src_dir", type=Path)
    parser.add_argument("dst_dir", type=Path)
    args = parser.parse_args(argv)
    count, skipped = unpack(args.src_dir, args.dst_dir)
    print(f"Extracted {count} stores, skipped {skipped} verified stores in {args.dst_dir}")
