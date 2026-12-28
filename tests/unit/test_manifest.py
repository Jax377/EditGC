"""Tests for manifest read/write round trips."""

from __future__ import annotations

from pathlib import Path

import pytest

from gconbench.data.manifest import (
    append_pair,
    count_rows,
    head,
    read_manifest,
    write_manifest,
)
from gconbench.schema import CanonicalPair


def test_round_trip(canonical_pair: CanonicalPair, tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    n = write_manifest(path, [canonical_pair, canonical_pair])
    assert n == 2
    pairs = list(read_manifest(path))
    assert len(pairs) == 2
    assert pairs[0] == canonical_pair


def test_count_rows_ignores_blank_lines(canonical_pair: CanonicalPair, tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    write_manifest(path, [canonical_pair])
    path.write_text(path.read_text() + "\n\n")
    assert count_rows(path) == 1


def test_read_manifest_reports_bad_row(tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_text("{not valid json}\n")
    with pytest.raises(ValueError, match="line 1"):
        list(read_manifest(path))


def test_head(canonical_pair: CanonicalPair, tmp_path: Path) -> None:
    path = tmp_path / "manifest.jsonl"
    write_manifest(path, [canonical_pair] * 5)
    assert len(head(path, n=3)) == 3


def test_append_pair_creates_and_appends(canonical_pair: CanonicalPair, tmp_path: Path) -> None:
    path = tmp_path / "nested" / "manifest.jsonl"
    append_pair(path, canonical_pair)
    append_pair(path, canonical_pair)
    pairs = list(read_manifest(path))
    assert len(pairs) == 2
    assert pairs[0] == canonical_pair


def test_append_pair_repairs_torn_tail(canonical_pair: CanonicalPair, tmp_path: Path) -> None:
    """A crash mid-append leaves a partial final line; the next append must
    truncate it instead of merging onto the fragment (audit D6)."""
    path = tmp_path / "m.jsonl"
    append_pair(path, canonical_pair)
    # Simulate the torn write: a fragment with no trailing newline.
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write('{"pair_id": "torn fragm')
    append_pair(path, canonical_pair)
    rows = list(read_manifest(path))
    assert len(rows) == 2
    assert all(r == canonical_pair for r in rows)


def test_write_manifest_is_atomic_on_iterator_failure(
    canonical_pair: CanonicalPair, tmp_path: Path
) -> None:
    """A lazy adapter stream raising mid-way must not destroy the previous
    manifest at the destination (audit D8)."""
    path = tmp_path / "m.jsonl"
    write_manifest(path, [canonical_pair])

    def _bad_stream():
        yield canonical_pair
        yield canonical_pair
        raise RuntimeError("adapter died")

    with pytest.raises(RuntimeError):
        write_manifest(path, _bad_stream())
    # Old content survives; no tmp litter.
    assert len(list(read_manifest(path))) == 1
    assert list(tmp_path.glob("*.tmp")) == []


_APPEND_WORKER = """
import sys
from gconbench.data.manifest import append_pair
from gconbench.schema import CanonicalPair
pair = CanonicalPair.model_validate_json(open(sys.argv[1], encoding="utf-8").read())
wid, n = sys.argv[3], int(sys.argv[4])
for i in range(n):
    # Rows of varying length, so an overwritten row can vanish without a trace.
    append_pair(sys.argv[2], pair.model_copy(update={"notes": f"{wid}-{i}" + "x" * (i % 37)}))
"""


def test_concurrent_appends_from_processes_lose_no_row(
    canonical_pair: CanonicalPair, tmp_path: Path
) -> None:
    # Generation lanes (cloud + local editors) append to ONE manifest from separate
    # processes. On Windows, "a" mode is seek-to-end + write, not an atomic append:
    # two writers can land on the same offset and one row silently overwrites the
    # other (2 rows lost in the 2026-10-14 holicity_fresh_test run).
    import os
    import subprocess
    import sys

    src = tmp_path / "pair.json"
    src.write_text(canonical_pair.model_dump_json(), encoding="utf-8")
    path = tmp_path / "manifest.jsonl"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    n_workers, n_rows = 4, 150
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _APPEND_WORKER, str(src), str(path), f"w{w}", str(n_rows)],
            env=env,
        )
        for w in range(n_workers)
    ]
    assert [p.wait(timeout=120) for p in procs] == [0] * n_workers

    notes = [p.notes for p in read_manifest(path)]
    assert len(notes) == n_workers * n_rows
    assert len(set(notes)) == n_workers * n_rows
