"""Reassemble and extract HoliCity archives under ``GCONBENCH_DATA_ROOT/holicity``.

Run after ``hf download yichaozhou/holicity --local-dir <data>/holicity``.

Multi-part files (``foo.tar-part-NN-of-MM``) are concatenated to ``foo.tar``,
then every ``.tar``, ``.tar.xz``, and ``.zip`` is extracted to a sibling
directory named after the archive stem. Each step writes a ``.done`` sentinel
so reruns are no-ops.
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from gconbench.utils.paths import data_root

PART_RE = re.compile(r"^(?P<prefix>.+)-part-(?P<idx>\d+)-of-(?P<total>\d+)$")
CHUNK = 8 * 1024 * 1024


def discover_parts(root: Path) -> dict[Path, list[Path]]:
    groups: dict[Path, list[tuple[int, int, Path]]] = defaultdict(list)
    for p in root.rglob("*-part-*-of-*"):
        if not p.is_file():
            continue
        m = PART_RE.match(p.name)
        if not m:
            continue
        target = p.with_name(m.group("prefix"))
        groups[target].append((int(m.group("idx")), int(m.group("total")), p))
    out: dict[Path, list[Path]] = {}
    for target, items in groups.items():
        items.sort(key=lambda t: t[0])
        totals = {t[1] for t in items}
        if len(totals) != 1:
            logger.warning(f"{target.name}: inconsistent part totals {totals}, skipping")
            continue
        (total,) = totals
        if len(items) != total:
            logger.warning(f"{target.name}: have {len(items)}/{total} parts, skipping")
            continue
        out[target] = [t[2] for t in items]
    return out


def reassemble(target: Path, parts: list[Path], cleanup: bool) -> None:
    sentinel = target.with_suffix(target.suffix + ".done")
    if sentinel.exists():
        logger.info(f"already reassembled: {target.name}")
        if cleanup:
            for part in parts:
                if part.exists():
                    part.unlink()
        return
    if target.exists():
        target.unlink()
    total_bytes = sum(p.stat().st_size for p in parts)
    with (
        target.open("wb") as out,
        tqdm(total=total_bytes, unit="B", unit_scale=True, desc=f"reassemble {target.name}") as bar,
    ):
        for part in parts:
            with part.open("rb") as src:
                while True:
                    buf = src.read(CHUNK)
                    if not buf:
                        break
                    out.write(buf)
                    bar.update(len(buf))
    sentinel.write_text("ok\n")
    if cleanup:
        for part in parts:
            part.unlink()


def extract(archive: Path, cleanup: bool) -> None:
    stem = archive.name
    for suffix in (".tar.xz", ".tar", ".zip"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    out_dir = archive.with_name(stem)
    sentinel = out_dir / ".extracted"
    if sentinel.exists():
        logger.info(f"already extracted: {archive.name}")
        if cleanup and archive.exists():
            archive.unlink()
        return
    out_dir.mkdir(exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            members = zf.namelist()
            for m in tqdm(members, desc=f"extract {archive.name}"):
                zf.extract(m, out_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            members = tf.getmembers()
            for m in tqdm(members, desc=f"extract {archive.name}"):
                tf.extract(m, out_dir, filter="data")
    sentinel.write_text("ok\n")
    if cleanup:
        archive.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cleanup-parts",
        action="store_true",
        help="delete *-part-* files after successful reassembly",
    )
    parser.add_argument(
        "--cleanup-archives",
        action="store_true",
        help="delete .tar/.tar.xz/.zip after successful extraction",
    )
    parser.add_argument("--dry-run", action="store_true", help="list planned actions, do nothing")
    args = parser.parse_args(argv)

    root = data_root() / "holicity"
    if not root.exists():
        logger.error(f"{root} does not exist. Download the dataset first.")
        return 1

    groups = discover_parts(root)
    logger.info(f"multi-part groups found: {len(groups)}")
    for target, parts in groups.items():
        if args.dry_run:
            logger.info(f"would reassemble {target.relative_to(root)} from {len(parts)} parts")
            continue
        reassemble(target, parts, cleanup=args.cleanup_parts)

    archives: list[Path] = []
    for pattern in ("*.tar.xz", "*.tar", "*.zip"):
        archives.extend(p for p in root.rglob(pattern) if p.is_file())
    archives = sorted(set(archives))
    logger.info(f"archives to extract: {len(archives)}")
    for archive in archives:
        if args.dry_run:
            logger.info(f"would extract {archive.relative_to(root)}")
            continue
        extract(archive, cleanup=args.cleanup_archives)

    logger.success("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
