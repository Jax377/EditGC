"""JSONL read/write for ``CanonicalPair`` manifests.

One pair per line, ``model_dump_json()`` format. Manifests are the durable
record of every benchmark dataset slice and are versioned in git.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from loguru import logger

from gconbench.schema import CanonicalPair


def write_manifest(path: str | Path, pairs: Iterable[CanonicalPair]) -> int:
    """Write pairs as JSONL. Returns the number of rows written.

    Atomic (tmp + replace): ``pairs`` is typically a lazy adapter stream, and
    truncating the destination before consuming it would destroy the previous
    manifest if the iterator raises mid-way. ``newline='\\n'`` keeps manifests
    byte-identical across Windows and Mac.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for pair in pairs:
                f.write(pair.model_dump_json() + "\n")
                count += 1
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return count


@contextmanager
def file_lock(path: str | Path) -> Iterator[None]:
    """Hold an exclusive cross-process lock on ``<path>.lock`` (a sidecar file).

    Generation lanes append to one manifest from separate processes. On Windows,
    ``"a"`` mode is seek-to-end + write, not an atomic append, so two writers can
    land on the same offset and one row overwrites the other (rows lost or lines
    corrupted). Every append and rewrite of a manifest goes through this lock.
    Readers do not take it. Not re-entrant: a nested lock on the same path in one
    process deadlocks on Windows.
    """
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as f:
        if sys.platform == "win32":
            import msvcrt

            t0 = time.monotonic()
            warned = False
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if not warned and time.monotonic() - t0 > 60:
                        logger.warning(f"waiting over 60 s for {lock_path} (a stuck writer?)")
                        warned = True
                    time.sleep(0.005)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def append_line(path: str | Path, line: str, *, repair_tail: bool = False) -> None:
    """Append one newline-terminated line under :func:`file_lock`.

    ``repair_tail`` first truncates a torn final line (``_repair_torn_tail``),
    inside the lock: an unlocked repair could cut another process's row.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        if repair_tail and path.exists():
            _repair_torn_tail(path)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")


def _repair_torn_tail(path: Path) -> None:
    """Truncate a torn final line (crash mid-write) back to the last newline.

    Without this, the next append concatenates a full row onto the fragment,
    producing one merged invalid line that makes ``read_manifest`` (and thus
    --resume, eval, and the viewer) raise forever. Dropping the fragment is
    safe: its cell is simply regenerated on resume.
    """
    size = path.stat().st_size
    if size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return
        pos = size
        last_nl = -1
        while pos > 0:
            step = min(4096, pos)
            f.seek(pos - step)
            data = f.read(step)
            idx = data.rfind(b"\n")
            if idx != -1:
                last_nl = pos - step + idx
                break
            pos -= step
        keep = last_nl + 1
        logger.warning(
            f"manifest {path}: dropping {size - keep} bytes of torn final line "
            f"(previous run crashed mid-append)"
        )
        f.truncate(keep)


def append_pair(path: str | Path, pair: CanonicalPair) -> None:
    """Append a single pair to a JSONL manifest, creating it if missing.

    Used by long-running generation runs so that Ctrl-C in hour 4 loses at
    most the in-flight cell, not the whole manifest. A torn final line from a
    previous hard crash is truncated (with a warning) before appending.
    """
    append_line(path, pair.model_dump_json(), repair_tail=True)


def read_manifest(path: str | Path) -> Iterator[CanonicalPair]:
    """Lazily yield ``CanonicalPair`` rows from a JSONL manifest.

    Raises ``ValueError`` with the line number on the first invalid row.
    """
    with open(path, encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                yield CanonicalPair.model_validate_json(line)
            except Exception as e:
                raise ValueError(f"Invalid pair at line {line_num}: {e}") from e


def dedupe_manifest_keep_last(path: str | Path) -> int:
    """Rewrite a manifest keeping the LAST row for each ``pair_id``.

    Regeneration re-runs a cell whose ``pair_id`` already has a row and appends
    the fresh one, so the manifest transiently holds two rows for that id (the
    same last-wins situation the resume docs describe). This collapses them,
    keeping the newest row per id and dropping the stale one. Returns the number
    of rows written. No-op-safe on a manifest with no duplicates.
    """
    path = Path(path)
    if not path.exists():
        return 0
    with file_lock(path):  # a concurrent append would be lost by the rewrite
        by_id: dict[str, CanonicalPair] = {}
        for pair in read_manifest(path):
            by_id[pair.pair_id] = pair  # later occurrence overwrites earlier
        return write_manifest(path, by_id.values())


def count_rows(path: str | Path) -> int:
    """Fast row count without full validation. Skips blank lines."""
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def head(path: str | Path, n: int = 1) -> list[CanonicalPair]:
    """Read the first ``n`` rows (validated)."""
    out: list[CanonicalPair] = []
    for pair in read_manifest(path):
        out.append(pair)
        if len(out) >= n:
            break
    return out


__all__ = [
    "append_pair",
    "count_rows",
    "dedupe_manifest_keep_last",
    "head",
    "read_manifest",
    "write_manifest",
]
